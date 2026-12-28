import json
import re


def read_records(path):
    with path.open(encoding="utf-8-sig") as stream:
        if path.suffix.lower() == ".jsonl":
            for index, line in enumerate(stream, 1):
                if line.strip():
                    yield index, json.loads(line)
        else:
            rows = json.load(stream)
            if isinstance(rows, dict):
                rows = [rows]
            if not isinstance(rows, list):
                raise ValueError(f"{path}: expected a JSON array of questions")
            yield from enumerate(rows, 1)


def group_questions(dataset, source, files, selected, task_for=None):
    grouped, seen = {}, set()
    for path in files:
        for index, row in read_records(path):
            where = f"{path}, record {index}"
            if not isinstance(row, dict):
                raise ValueError(f"{where}: expected a question record")
            scene = row.get("scene_id", row.get("scan_id"))
            if not isinstance(scene, str) or not re.fullmatch(r"[a-zA-Z0-9_-]+", scene):
                raise ValueError(f"{where}: missing or invalid scene_id")
            if selected is not None and scene not in selected:
                continue
            task = task_for(path, row) if task_for else "scanqa"
            if not task:
                raise ValueError(f"{where}: specify dialog or task_decomposition via the task field or filename")
            question = row.get("question")
            if not isinstance(question, str) or not question.strip():
                raise ValueError(f"{where}: missing or invalid question")
            question_id = row.get("question_id", f"{task}:{path.stem}:{index}")
            if type(question_id) not in (str, int) or not str(question_id).strip():
                raise ValueError(f"{where}: invalid question_id")
            key = task, scene, str(question_id)
            if key in seen:
                raise ValueError(f"{where}: duplicate question ID {question_id} in {scene} for {task}")
            seen.add(key)
            item = {
                "scan_id": scene,
                "question_id": question_id,
                "caption": question.strip(),
                "task": task,
            }
            for field in ("query_object", "key_object"):
                names = row.get(field)
                if isinstance(names, list) and names and all(isinstance(n, str) and n.strip() for n in names):
                    item["object_names"] = [name.strip() for name in names]
                    break
            grouped.setdefault(scene, []).append(item)
    if not grouped:
        raise ValueError(f"No matching {dataset} questions in {source}. Check --val_file.")
    return grouped
