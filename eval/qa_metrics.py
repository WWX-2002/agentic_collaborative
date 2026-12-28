import argparse
import os
import subprocess
from collections import defaultdict
from pathlib import Path

from parse_query import parse_3d_llm, parse_scanqa
from parse_query.questions import read_records
from .utils import predictions


def _answers(row):
    refs = row.get("answers", row.get("gt_answer", row.get("answer")))
    if isinstance(refs, str):
        refs = [refs]
    if not isinstance(refs, list) or not refs or not all(isinstance(a, str) and a.strip() for a in refs):
        raise ValueError(f"Missing reference answers for {row.get('question_id', row.get('question'))}")
    return refs


def _references(dataset, source):
    refs = {}
    sources = parse_3d_llm.sources if dataset == "3d_llm" else parse_scanqa.sources
    for path in sources(source):
        for index, row in read_records(path):
            task = parse_3d_llm.task_for(path, row) if dataset == "3d_llm" else "scanqa"
            scene = row.get("scene_id", row.get("scan_id"))
            qid = row.get("question_id", f"{task}:{path.stem}:{index}")
            key = task, scene, str(qid)
            if key in refs:
                raise ValueError(f"Duplicate annotation for {key}")
            refs[key] = row["question"].strip(), row
    return refs


def _caption_scores(pairs):
    try:
        from pycocoevalcap.bleu.bleu import Bleu
        from pycocoevalcap.cider.cider import Cider
        from pycocoevalcap.meteor.meteor import Meteor
        from pycocoevalcap.rouge.rouge import Rouge
        from pycocoevalcap.tokenizer.ptbtokenizer import PTBTokenizer

        subprocess.run(["java", "-version"], check=True, capture_output=True)
    except (ImportError, OSError, subprocess.CalledProcessError) as exc:
        raise ValueError("--caption_metrics requires pycocoevalcap and a working Java runtime") from exc

    tokenizer = PTBTokenizer()
    refs = tokenizer.tokenize({i: [{"caption": a} for a in answers] for i, (_, answers) in enumerate(pairs)})
    hyps = tokenizer.tokenize({i: [{"caption": pred}] for i, (pred, _) in enumerate(pairs)})
    bleu, _ = Bleu(4).compute_score(refs, hyps, verbose=0)
    scores = {f"BLEU-{i}": score for i, score in enumerate(bleu, 1)}
    for name, scorer in (("METEOR", Meteor()), ("ROUGE-L", Rouge()), ("CIDEr", Cider())):
        scores[name] = scorer.compute_score(refs, hyps)[0]
    return scores


def evaluate(dataset, pred_dir, anno_file, caption_metrics=False, task=None):
    groups = defaultdict(list)
    refs, seen = None, set()
    for row in predictions(pred_dir):
        kind = "scanqa" if dataset == "scanqa" else parse_3d_llm.task_name(row.get("task", task))
        if not kind:
            raise ValueError("Missing 3D-LLM task. For legacy results supply --task dialog or task_decomposition.")
        if task and kind != task:
            continue
        scene = row.get("scene_id", row.get("scan_id"))
        key = kind, scene, str(row.get("question_id"))
        if "question_id" in row:
            if key in seen:
                raise ValueError(f"Duplicate prediction for {key}")
            seen.add(key)
        if "gt_answer" in row or "answers" in row:
            answers = _answers(row)
        else:
            if refs is None:
                refs = _references(dataset, Path(anno_file))
            if key not in refs or row["question"].strip() != refs[key][0]:
                raise ValueError(f"No matching question for {key} in {anno_file}")
            answers = _answers(refs[key][1])
        pred = row["pred_answer" if dataset == "scanqa" else "pred"]
        if pred is not None and not isinstance(pred, str):
            raise ValueError(f"Expected a text prediction for {key}")
        groups[kind].append((pred or "", answers))
    if not groups:
        raise ValueError(f"No matching predictions in {pred_dir}")

    def normalize(text):
        return text if dataset == "scanqa" else text.strip().lower()

    for kind, pairs in sorted(groups.items()):
        hits = sum(normalize(pred) in map(normalize, answers) for pred, answers in pairs)
        print(f"{kind}  Queries: {len(pairs)}  EM: {100 * hits / len(pairs):.2f}% ({hits}/{len(pairs)})")
        if caption_metrics:
            for name, value in _caption_scores(pairs).items():
                print(f"{name}: {100 * value:.2f}")


def run_cli(dataset):
    data = Path(os.getenv("DATA_ROOT", Path(os.getenv("SEE_GROUND_ROOT", ".")) / "data"))
    output = Path(os.getenv("SEE_GROUND_OUTPUT_DIR", f"outputs/{dataset}"))
    parser = argparse.ArgumentParser(description=f"Evaluate {dataset} answers")
    parser.add_argument("--pred_dir", type=Path, default=output / "pred")
    parser.add_argument("--data_root", type=Path, default=data)
    parser.add_argument("--anno_file", type=Path)
    parser.add_argument("--caption_metrics", action="store_true", help="Also use pycocoevalcap and Java")
    if dataset == "3d_llm":
        parser.add_argument("--task", choices=["dialog", "task_decomposition"])
    args = parser.parse_args()
    source = args.anno_file or args.data_root / ("ScanQA/ScanQA_v1.0_val.json" if dataset == "scanqa" else "3D-LLM")
    try:
        evaluate(dataset, args.pred_dir, source, args.caption_metrics, getattr(args, "task", None))
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))
