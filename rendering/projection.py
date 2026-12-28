from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .numpy_render import PinholeCamera, rasterize_numpy


def label_font(size):
    try:
        return ImageFont.truetype("DejaVuSans.ttf", size)
    except OSError:
        return ImageFont.load_default()


def rasterize_scene(scan_pc, eye, at, up, image_size, device, points_per_pixel):
    if device == "numpy":
        return rasterize_numpy(scan_pc, eye, at, up, image_size)

    import torch
    from pytorch3d.renderer import (
        AlphaCompositor,
        PerspectiveCameras,
        PointsRasterizationSettings,
        PointsRasterizer,
        look_at_view_transform,
    )
    from pytorch3d.structures import Pointclouds

    with torch.no_grad():
        pc = torch.as_tensor(scan_pc, dtype=torch.float32, device=device)
        cloud = Pointclouds(points=[pc[:, :3].contiguous()], features=[pc[:, 3:6].contiguous()])
        rotation, translation = look_at_view_transform(
            eye=(tuple(eye),), at=(tuple(at),), up=(up,), device=device
        )
        cameras = PerspectiveCameras(device=device, R=rotation, T=translation)
        settings = PointsRasterizationSettings(
            image_size=image_size, radius=0.01, points_per_pixel=points_per_pixel,
            bin_size=0 if pc.device.type == "cpu" else None,
        )
        fragments = PointsRasterizer(cameras=cameras, raster_settings=settings)(cloud)
        weights = 1 - fragments.dists.permute(0, 3, 1, 2) / settings.radius**2
        compositor = AlphaCompositor(background_color=(1.0, 1.0, 1.0))
        rgb = compositor(
            fragments.idx.long().permute(0, 3, 1, 2), weights, cloud.features_packed().T
        )
        pixels = rgb[0].permute(1, 2, 0).clamp(0, 1).mul(255).byte().cpu().numpy()
        return Image.fromarray(pixels), fragments, cameras


def visible_instance_pixels(scan_pc, objects, point_index, depth):
    indices, depth = np.asarray(point_index), np.asarray(depth)
    valid = (indices >= 0) & (indices < len(scan_pc)) & (depth > 0) & np.isfinite(depth)
    ys, xs = np.nonzero(valid)
    if not len(xs):
        return {}
    xyz = np.asarray(scan_pc)[indices[valid], :3]
    remaining = np.ones(len(xs), dtype=bool)
    pixels = {}
    for obj in sorted(objects, key=lambda item: np.prod(item["bbox_3d"][3:6])):
        instance = int(obj["bbox_id"])
        if instance in pixels:
            continue
        box = np.asarray(obj["bbox_3d"], dtype=np.float32)
        inside = remaining.copy()
        for dim in range(3):
            inside &= np.abs(xyz[:, dim] - box[dim]) <= box[dim + 3] * 0.5 + 1e-5
        if not inside.any():
            continue
        remaining[inside] = False
        u, v = xs[inside], ys[inside]
        k = np.argmin((u - np.median(u)) ** 2 + (v - np.median(v)) ** 2)
        pixels[instance] = (int(u[k]), int(v[k]))
    return pixels


def draw_instance_ids(image, pixels, font_size):
    draw = ImageDraw.Draw(image)
    font = label_font(font_size)
    placed = {}
    for instance, (x, y) in pixels.items():
        if not (0 <= x < image.width and 0 <= y < image.height):
            continue
        text = str(instance)
        left, top, right, bottom = draw.textbbox((0, 0), text, font=font)
        w, h = right - left + 4, bottom - top + 4
        if w > image.width or h > image.height:
            continue
        offsets = [(0, 0), (0, -h), (0, h), (-w, 0), (w, 0),
                   (-w, -h), (w, -h), (-w, h), (w, h)]
        for dx, dy in offsets:
            u = max(0, min(round(x + dx - w / 2), image.width - w))
            v = max(0, min(round(y + dy - h / 2), image.height - h))
            if any(u < x1 and v < y1 and u + w > x0 and v + h > y0
                   for x0, y0, x1, y1 in placed.values()):
                continue
            placed[instance] = (u, v, u + w, v + h)
            if dx or dy:
                draw.line((x, y, u + w / 2, v + h / 2), fill="red")
            draw.rectangle((u, v, u + w - 1, v + h - 1), fill="white")
            draw.text((u + 2 - left, v + 2 - top), text, font=font, fill="red")
            break
    return list(placed)


def label_instances(image, cameras, objects, font_size, grid_size):
    boxes = {int(obj["bbox_id"]): obj for obj in objects}
    if not boxes:
        return []
    points = []
    for obj in boxes.values():
        x, y, z, _, _, height = obj["bbox_3d"]
        points.append([x, y, z + height / 2])
    if isinstance(cameras, PinholeCamera):
        screen = cameras.project(points).tolist()
    else:
        import torch

        points = torch.tensor(points, dtype=torch.float32, device=cameras.device)
        screen = cameras.transform_points_screen(points, image_size=((image.height, image.width),))
        screen = screen.cpu().tolist()
    pixels = {i: (x, y) for i, (x, y, z) in zip(boxes, screen) if z > 0}
    drawn = draw_instance_ids(image, pixels, font_size)
    return [{"Object_ID": i, "Type": boxes[i]["target"],
             "xy": [pixels[i][0] * grid_size / image.width, pixels[i][1] * grid_size / image.height]}
            for i in drawn]


def save_image(image, save_dir, filename):
    path = Path(save_dir or ".") / filename
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path)
    return str(path)


def render_point_cloud_with_pytorch3d_with_objects(
    objects, targets, anchors, center, scan_pc, save_dir=None, image_size=680,
    draw_id=True, draw_img=True, device="cuda", *, view_position, look_at, return_ids=False,
):
    eye = [*view_position[:2], view_position[2] if len(view_position) > 2 else center[2] + 1.5]
    at = [*look_at[:2], look_at[2] if len(look_at) > 2 else center[2]]
    if np.allclose(eye, at):
        raise ValueError("Camera position and look_at must differ")
    up = (0, 1, 0) if np.allclose(eye[:2], at[:2]) else (0, 0, 1)
    image, fragments, _ = rasterize_scene(scan_pc, eye, at, up, image_size, device, 10)
    if not draw_img:
        image = Image.new("RGB", image.size, "white")
    drawn = []
    if draw_id:
        idx, depth = fragments.idx[0, :, :, 0], fragments.zbuf[0, :, :, 0]
        if device != "numpy":
            idx, depth = idx.cpu().numpy(), depth.cpu().numpy()
        pixels = visible_instance_pixels(scan_pc, [*anchors, *targets], idx, depth)
        drawn = draw_instance_ids(image, pixels, max(13, image_size // 34))
    path = save_image(image, save_dir, "rendered.png")
    return (path, drawn) if return_ids else path
