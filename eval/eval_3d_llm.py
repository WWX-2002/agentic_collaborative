if not __package__:
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eval.qa_metrics import run_cli


if __name__ == "__main__":
    run_cli("3d_llm")
