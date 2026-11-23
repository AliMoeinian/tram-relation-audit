"""Launch the offline-capable LM Studio runner with the current Python."""
import argparse
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--install", action="store_true")  # Retain compatibility with the old launcher.
    args, forwarded = parser.parse_known_args()
    if args.install:
        print("The runner and scorer use Python's standard library. No pip install is needed.", flush=True)
    result = subprocess.run([sys.executable, str(ROOT / "local/scripts/run_local.py"), *forwarded])
    raise SystemExit(result.returncode)


if __name__ == "__main__":
    main()
