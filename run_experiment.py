"""Dispatch preserved experiment entry points in isolated Python processes."""

import argparse
import json
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parent


def entries():
    return json.loads((ROOT / "experiments.json").read_text(encoding="utf-8"))


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    choices = entries()
    if not argv or argv[0] in ("--list", "--help", "-h"):
        print("Usage: python run_experiment.py NAME [original script arguments]")
        for name, row in choices.items():
            print(f"  {name}: {row['script']}")
        return 0
    name, arguments = argv[0], argv[1:]
    if name not in choices:
        raise ValueError(f"Unknown experiment: {name}; use --list")
    script = (ROOT / choices[name]["script"]).resolve()
    if not script.is_relative_to(ROOT) or not script.is_file():
        raise ValueError("Missing or unsafe experiment entry")
    # Keep user-supplied relative data paths relative to the caller's directory.
    return subprocess.call([sys.executable, str(script), *arguments])


if __name__ == "__main__":
    raise SystemExit(main())
