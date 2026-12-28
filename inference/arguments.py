import argparse
import os
from pathlib import Path

import numpy as np

from agents.perception_agent import PERCEPTION_MODEL
from agents.planning_agent import PLANNING_MODEL
from parse_query.queries import QA_SOURCES, resolve_inputs


def arguments(dataset, argv=None):
    is_qa = dataset in QA_SOURCES
    parser = argparse.ArgumentParser(description=f"Agentic 3D understanding for {dataset}")
    parser.add_argument("--dataset", choices=[dataset], default=dataset)
    parser.add_argument("--data_root", type=Path, default=os.getenv("DATA_ROOT"),
                        help="Directory containing annotations, vil3dref and object lookup tables")
    parser.add_argument("--seeground_root", type=Path, default=os.getenv("SEE_GROUND_ROOT", "."),
                        help="Existing SeeGround checkout containing data/")
    parser.add_argument("--check_inputs", action="store_true", help="Check local inputs without a model request")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--anno_file", type=Path, help="Annotation file or directory for this task")
    if not is_qa:
        source.add_argument("--language_annotation_dir", type=Path, help="Existing per-scene query JSON files")
        source.add_argument("--subset_csv", type=Path, help="VLM-Grounder 250-query CSV")
        parser.add_argument("--label_map_file", type=Path, help="ScanNet class TSV for ScanRefer groups")
    else:
        parser.set_defaults(subset_csv=None, language_annotation_dir=None)
    parser.add_argument("--gt_bbox_dir", type=Path, default=os.getenv("SEE_GROUND_GT_BBOX_DIR"))
    parser.add_argument("--pred_bbox_dir", type=Path, default=os.getenv("SEE_GROUND_PRED_BBOX_DIR"),
                        help="Per-scene object tables matching the aligned point clouds")
    parser.add_argument("--pcd_dir", "--original_pcd_dir", type=Path,
                        default=os.getenv("SEE_GROUND_PCD_DIR"))
    parser.add_argument("--val_file", type=Path, help="Optional scene ID list")
    parser.add_argument("--output_dir", type=Path, default=os.getenv("SEE_GROUND_OUTPUT_DIR"))
    parser.add_argument("--overwrite", action="store_true", help="Recompute rooms with existing predictions")
    parser.add_argument("--save_trace", action="store_true", help="Retain images, maps and per-round diagnostics")
    parser.add_argument("--openai_api_key", default=os.getenv("OPENAI_API_KEY", "EMPTY"))
    parser.add_argument("--openai_api_base", default=os.getenv("OPENAI_BASE_URL", "http://localhost:8000/v1"))
    parser.add_argument("--model_name", default=os.getenv("SEE_GROUND_MODEL", PLANNING_MODEL))
    parser.add_argument("--perception_model", default=os.getenv("PERCEPTION_MODEL", PERCEPTION_MODEL))
    parser.add_argument("--perception_openai_api_base", default=os.getenv("PERCEPTION_OPENAI_BASE_URL"),
                        help="Optional independent OpenAI-compatible Perception endpoint")
    parser.add_argument("--perception_openai_api_key", default=os.getenv("PERCEPTION_OPENAI_API_KEY"),
                        help="Key for the optional Perception endpoint")
    parser.add_argument("--max_rounds", type=int, default=6)
    parser.add_argument("--viewpoints_per_round", type=int, default=8)
    parser.add_argument("--pose_threshold", type=float, default=0.8)
    parser.add_argument("--pose_theta", type=float, help="Fixed rotation scale in radians")
    parser.add_argument("--pose_d", type=float, help="Fixed translation scale in metres")
    parser.add_argument("--grid_size", type=int, default=16, help="Number of cells per BEV axis")
    parser.add_argument("--camera_z_offset", type=float, default=1.5,
                        help="Planned camera Z offset in metres relative to the scene centre")
    parser.add_argument("--top_crop", type=float, default=0.3, help="Discard upper metres, 0 for pre-cropped scenes")
    parser.add_argument("--render_only", action="store_true", help="Ablation without real frames")
    parser.add_argument("--use_image", action=argparse.BooleanOptionalAction, default=True,
                        help="Enable point-cloud rendering. Real frames can be used separately.")
    parser.add_argument("--image_size", type=int, default=512)
    parser.add_argument("--render_device", default="cuda", help="PyTorch3D device or numpy for CPU rendering")
    parser.add_argument("--real_view_manifest_dir", type=Path, default=os.getenv("SEE_GROUND_REAL_VIEWS"))
    parser.add_argument("--real_frame_root", type=Path, default=os.getenv("SEE_GROUND_REAL_FRAME_ROOT"))
    parser.add_argument("--real_pose_root", type=Path, default=os.getenv("SEE_GROUND_REAL_POSE_ROOT"))
    parser.add_argument("--RT_file", type=Path, help="Directory of aligned frame_pose_align/<scene>.json files")
    parser.add_argument("--intrinsic_root", type=Path, default=os.getenv("SEE_GROUND_INTRINSIC_ROOT"))
    parser.add_argument("--alignment_root", type=Path, default=os.getenv("SEE_GROUND_ALIGNMENT_ROOT"))
    parser.add_argument("--real_view_stride", type=int, default=1)
    parser.add_argument("--max_real_frames", type=int, default=0, help="0 uses all valid frames")
    args = parser.parse_args(argv)
    args.data_root = args.data_root or args.seeground_root / "data"
    query_dir = None if is_qa else os.getenv("SEE_GROUND_QUERY_DIR")
    if query_dir and not any((args.anno_file, args.subset_csv, args.language_annotation_dir)):
        args.language_annotation_dir = Path(query_dir)
    resolve_inputs(args)
    if args.output_dir is None:
        args.output_dir = Path("outputs") / (f"{dataset}_250" if args.subset_csv else dataset)
    if min(args.image_size, args.max_rounds, args.viewpoints_per_round,
           args.real_view_stride) < 1 or args.max_real_frames < 0 or not (0 <= args.pose_threshold <= 2):
        parser.error("Use positive sizes/counts and a pose threshold in [0, 2]")
    if not 1 <= args.grid_size <= args.image_size:
        parser.error("grid_size must be between 1 and image_size")
    if not np.isfinite(args.camera_z_offset):
        parser.error("camera_z_offset must be finite")
    if not np.isfinite(args.top_crop) or args.top_crop < 0 or any(
            v is not None and not (np.isfinite(v) and v > 0) for v in (args.pose_theta, args.pose_d)):
        parser.error("top_crop must be nonnegative and pose normalizers finite and positive")
    if args.render_only and not args.use_image:
        parser.error("--render_only requires point-cloud rendering")
    if args.render_only:
        return args
    if not any((args.real_frame_root, args.real_pose_root, args.intrinsic_root, args.RT_file,
                args.real_view_manifest_dir)) and args.use_image:
        data = args.data_root / "scanrefer"
        if (data / "scannet_color").is_dir() and (data / "intrinsic").is_dir():
            args.real_frame_root, args.intrinsic_root = data / "scannet_color", data / "intrinsic"
            if (data.parent / "frame_pose_align").is_dir():
                args.RT_file = data.parent / "frame_pose_align"
            else:
                args.real_pose_root = data / "pose"
    if any((args.real_frame_root, args.real_pose_root, args.intrinsic_root, args.RT_file)):
        if (not args.real_frame_root or not args.intrinsic_root or
                bool(args.real_pose_root) == bool(args.RT_file) or args.real_view_manifest_dir):
            parser.error("Provide RGB and intrinsics with either raw poses or --RT_file, or use a manifest alone")
    if args.use_image and not (args.real_frame_root or args.real_view_manifest_dir):
        args.render_only = True
    return args
