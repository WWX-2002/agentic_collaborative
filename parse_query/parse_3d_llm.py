import re
from pathlib import Path

from .questions import group_questions


_TASKS = {
    "dialog": "dialog",
    "dialogue": "dialog",
    "chat": "dialog",
    "task": "task_decomposition",
    "decomposition": "task_decomposition",
}


def task_name(name):
    tokens = set(re.split(r"[^a-z0-9]+", str(name).lower()))
    tasks = {_TASKS[token] for token in tokens if token in _TASKS}
    return tasks.pop() if len(tasks) == 1 else None


def sources(source):
    if source.is_file():
        return [source]
    if source.is_dir():
        files = []
        for child in source.iterdir():
            if child.is_dir() and task_name(child.name):
                files.extend(p for p in child.iterdir() if p.is_file())
            elif child.is_file():
                files.append(child)
        files = sorted(p for p in files if p.suffix.lower() in {".json", ".jsonl"})
        if files:
            return files
    raise FileNotFoundError(
        f"Missing held-in dialog or task decomposition annotations at {source}. See README section 3 or set --anno_file."
    )


def task_for(path, row):
    if "task" in row:
        return task_name(row["task"])
    return task_name(path.stem) or task_name(path.parent.name)


def parse_queries(source, selected=None):
    return group_questions("3d_llm", source, sources(Path(source)), selected, task_for)
