import re
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


class ReleaseHygieneTests(unittest.TestCase):
    def test_required_release_files_exist(self):
        required = {
            ".gitignore",
            "LICENSE",
            "README.md",
            "requirements.txt",
            "checkpoint_init.py",
            "schema.py",
        }
        missing = sorted(name for name in required if not (ROOT / name).exists())
        self.assertEqual([], missing)

    def test_python_sources_do_not_expose_private_or_legacy_names(self):
        forbidden = {
            "absolute Linux home": re.compile(r"/home/", re.IGNORECASE),
            "absolute Windows user path": re.compile(r"[A-Za-z]:\\\\Users\\\\", re.IGNORECASE),
            "personal username": re.compile(r"lijianyi", re.IGNORECASE),
            "personal IDE path": re.compile(r"PycharmProjects", re.IGNORECASE),
            "discarded CECG name": re.compile(r"cecg", re.IGNORECASE),
        }
        findings = []
        for path in sorted(ROOT.rglob("*.py")):
            if "tests" in path.parts:
                continue
            text = path.read_text(encoding="utf-8")
            for label, pattern in forbidden.items():
                if pattern.search(text):
                    findings.append(f"{path.relative_to(ROOT)}: {label}")
        self.assertEqual([], findings)

    def test_generated_and_private_artifacts_are_ignored(self):
        ignore_text = (ROOT / ".gitignore").read_text(encoding="utf-8")
        for pattern in ("__pycache__/", "*.py[cod]", "data/**", "checkpoints/"):
            self.assertIn(pattern, ignore_text)


if __name__ == "__main__":
    unittest.main()
