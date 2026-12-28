from pathlib import Path

from .questions import group_questions


def sources(source):
    if source.is_file():
        return [source]
    if source.is_dir():
        files = sorted(p for p in source.iterdir() if p.is_file() and p.suffix.lower() in {".json", ".jsonl"})
        if files:
            return files
    raise FileNotFoundError(f"Missing ScanQA validation JSON at {source}. See README section 3 or set --anno_file.")


def parse_queries(source, selected=None):
    return group_questions("scanqa", source, sources(Path(source)), selected)
