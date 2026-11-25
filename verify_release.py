"""Verify release bytes and syntax without importing training modules."""

import ast
import hashlib
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parent


def sha(path):
    with path.open("rb") as stream:
        return hashlib.sha256(stream.read()).hexdigest()


def main():
    manifest = json.loads((ROOT / "release_manifest.json").read_text(encoding="utf-8"))
    errors = []
    for name, digest in manifest["file_sha256"].items():
        path = (ROOT / name).resolve()
        if not path.is_relative_to(ROOT) or not path.is_file() or sha(path) != digest:
            errors.append(f"Missing/changed file: {name}")
        elif path.suffix == ".py":
            try:
                ast.parse(path.read_text(encoding="utf-8-sig"), filename=name)
            except SyntaxError as exc:
                errors.append(f"Python syntax: {name}: {exc}")
    if errors:
        print("\n".join(errors), file=sys.stderr)
        return 1
    print(f"Release verification PASSED: {len(manifest['file_sha256'])} files.")
    print("No models loaded, training, ranking inference, or timing performed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
