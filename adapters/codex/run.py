"""Codex entry point. Render one image with the approved daily settings."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
from run_daily import arguments, run_args

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    arguments(parser)
    args = parser.parse_args()
    try:
        print(run_args(args))
    except ModuleNotFoundError as exc:
        parser.exit(1, f"{exc}. Install requirements-studio.txt for --studio.\n")
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")
