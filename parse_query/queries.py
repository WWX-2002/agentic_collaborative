from pathlib import Path

from utils.data_utils import load_bboxes, load_json
from . import parse_3d_llm, parse_nr3d, parse_scanqa, parse_scanrefer
from .subset import load_subset


PARSERS = {
    "scanrefer": parse_scanrefer.parse_queries,
    "nr3d": parse_nr3d.parse_queries,
    "scanqa": parse_scanqa.parse_queries,
    "3d_llm": parse_3d_llm.parse_queries,
}
QA_SOURCES = {"scanqa": "ScanQA/ScanQA_v1.0_val.json", "3d_llm": "3D-LLM"}


def _existing(*paths):
    for path in paths:
        if path.is_file() or (path.is_dir() and any(path.iterdir())):
            return path
    return paths[0]


def resolve_inputs(args):
    data = args.data_root
    dataset = args.dataset
    shared = {"scanqa": "nr3d", "3d_llm": "scanrefer"}.get(dataset, dataset)
    roots = (data / "seeground_object_lookup_table" / shared,
             data / shared / "object_lookup_table",
             data.parent / "seeground_object_lookup_table" / shared)
    tables = next((root for root in roots if any(root.glob("*/*.json"))), roots[0])
    args.gt_bbox_dir = args.gt_bbox_dir or tables / "gt"
    if not args.pred_bbox_dir:
        args.pred_bbox_dir = args.gt_bbox_dir if shared == "nr3d" else tables / "pred"
    args.alignment_root = args.alignment_root or data / "scannet/scans_axis_alignment_matrices.json"
    cloud = "scan_data/pcd_with_global_alignment"
    args.pcd_dir = args.pcd_dir or _existing(data / "vil3dref" / cloud, data / "referit3d" / cloud,
                                            data.parent / "referit3d" / cloud)
    if dataset in QA_SOURCES:
        args.anno_file = args.anno_file or data / QA_SOURCES[dataset]
        return
    if args.subset_csv or args.language_annotation_dir:
        return
    if not args.anno_file:
        base = data / dataset
        if dataset == "scanrefer":
            args.anno_file = _existing(data / "ScanRefer/ScanRefer_filtered_val.json",
                                       base / "ScanRefer_filtered_val.json")
        else:
            args.anno_file = _existing(data / "Nr3D/Nr3D.jsonl", base / "nr3d.jsonl",
                                       base / "Nr3D.jsonl", data / "Nr3D/nr3d.jsonl")
        if not args.anno_file.is_file() and (base / "query").is_dir():
            args.anno_file = None
            args.language_annotation_dir = base / "query"
            return
    split = data / "scannet/scannetv2_val.txt"
    if not args.val_file and split.is_file():
        args.val_file = split
    if dataset == "scanrefer" and not args.label_map_file:
        label_map = "annotations/meta_data/scannetv2-labels.combined.tsv"
        args.label_map_file = _existing(args.pcd_dir.parent.parent / label_map,
                                        data / "vil3dref" / label_map, data / "referit3d" / label_map)


def load_qa_queries(dataset, source, selected=None):
    if dataset not in QA_SOURCES:
        raise ValueError(f"Unsupported dataset: {dataset}")
    return PARSERS[dataset](source, selected)


def load_queries(args, parser=None):
    selected = set(args.val_file.read_text(encoding="utf-8").split()) if args.val_file else None
    parser = parser or PARSERS[args.dataset]
    if args.dataset in QA_SOURCES:
        return parser(args.anno_file, selected)
    if args.anno_file and not args.anno_file.is_file():
        raise FileNotFoundError(f"Missing annotations at {args.anno_file}. See README section 3 or set --anno_file.")
    if args.subset_csv:
        grouped = load_subset(args.subset_csv, args.dataset)
    elif args.language_annotation_dir:
        grouped = {}
        for path in sorted(args.language_annotation_dir.glob("*.json")):
            if selected is None or path.stem in selected:
                grouped[path.stem] = [r for r in load_json(path) if r["scan_id"] == path.stem]
    else:
        grouped = parser(args.anno_file, selected)
    grouped = {room: rows for room, rows in grouped.items() if rows and
               (selected is None or room in selected)}
    if not grouped:
        source = args.subset_csv or args.language_annotation_dir or args.anno_file
        raise ValueError(f"No matching queries in {source}. Check --data_root and --val_file.")
    for room in grouped:
        if not room or room in {".", ".."} or Path(room).name != room:
            raise ValueError(f"Invalid scene ID: {room!r}")

    for directory in {args.gt_bbox_dir, args.pred_bbox_dir}:
        missing = sorted(s for s in grouped if not (directory / f"{s}.json").is_file())
        if missing:
            raise FileNotFoundError(f"{directory}: missing {len(missing)} SeeGround table(s) "
                                    f"including {missing[0]}. See README section 4 or check --val_file.")

    labels = None
    if args.anno_file and args.dataset == "scanrefer":
        labels = parse_scanrefer.load_class_ids(args.label_map_file)
    for room, rows in grouped.items():
        boxes = load_bboxes(room, args.gt_bbox_dir)
        missing_ids = {int(row["target_id"]) for row in rows} - boxes.keys()
        if missing_ids:
            raise ValueError(f"{room}: missing GT IDs {sorted(missing_ids)} in {args.gt_bbox_dir}")
        if labels is not None:
            parse_scanrefer.mark_unique(rows, boxes, labels)
    return grouped
