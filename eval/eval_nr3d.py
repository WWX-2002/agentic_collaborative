if __package__:
    from .utils import evaluate, run_cli
else:
    from utils import evaluate, run_cli


def main(pred_dir):
    evaluate(pred_dir, "nr3d")


if __name__ == "__main__":
    run_cli("nr3d")
