"""Command-line entry point for the reusable preprocessing pipeline."""

from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from auto_preprocessing.pipeline import main  # noqa: E402


if __name__ == "__main__":
    main()
