import copy
from contextlib import redirect_stdout, redirect_stderr
import io
import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import run_lecard_seed_repeat as repeat

cv = repeat.cv


class FakeBackend:
    events = []

    def __init__(self, args, directory, provenance):
        self.args, self.directory, self.provenance = args, directory, provenance

    def train(self, resume):
        assert self.args.seed == self.args.training_seed == self.provenance["training_seed"]
        roles = cv.calibration.read_json(self.directory / "split_manifest.json")["fold"]["roles"]
        cases = {row["case_id"] for row in cv.case_rows(self.directory / "training_cases.jsonl")}
        assert not (set(roles["test"] + roles["calibration"]) & cases)
        model = self.directory / "model"
        model.mkdir()
        (model / "best.pt").write_bytes(cv.object_hash(self.provenance).encode())
        self.events.append(("train", self.provenance["fold_index"], self.args.training_seed))
        return {"best_epoch": 0, "best_metric": "ndcg@10", "best_metric_value": 1.0}

    def score(self, role, groups):
        if role == "test":
            assert (self.directory / "calibration.json").is_file()
        self.events.append((role, self.provenance["fold_index"], self.args.training_seed))
        return {qid: {cid: float(label) for cid, label, _ in pairs}
                for qid, pairs in groups.items()}

    def close(self):
        self.events.append(("close", self.provenance["fold_index"], self.args.training_seed))


def fake_selection(scores, groups, step, metric):
    cv.validate_scores(scores, groups, ("bm25", "tfidf", "charge", "lse"))
    methods = {name: {} for name in cv.SINGLES}
    methods.update({name: {"weights": {expert: 1 / len(experts) for expert in experts}}
                    for name, experts in cv.FUSIONS.items()})
    return {"metric": metric, "lexical_backbone": "bm25",
            "selected_method": "fusion_bm25_model", "methods": methods,
            "uses_test_results": False}


class SeedRepeatTests(unittest.TestCase):
    def fixture(self, root):
        for name in repeat.CODE_FILES:
            shutil.copyfile(ROOT / name, root / name)
        data = root / "data"
        data.mkdir()
        qids = [f"query_{i}" for i in range(107)]
        cases = [{"case_id": qid, "raw_text": f"query text {qid}", "charges": []} for qid in qids]
        cases += [{"case_id": str(i), "raw_text": f"candidate text {i}", "charges": []}
                  for i in range(1, 102)]
        (data / "cases.jsonl").write_text(
            "".join(json.dumps(row) + "\n" for row in cases), encoding="utf-8")
        all_rows = {
            qid: [{"case_id_a": qid, "case_id_b": str(cid),
                   "label": int(cid == 1), "relevance": 3 if cid == 1 else 0,
                   "pair_type": "positive" if cid == 1 else "negative"}
                  for cid in range(1, 102 if index < 18 else 101)]
            for index, qid in enumerate(qids)}
        for offset, split in enumerate(("train", "val", "test")):
            (data / f"{split}_pairs.jsonl").write_text(
                "".join(json.dumps(row) + "\n" for qid in qids[offset::3] for row in all_rows[qid]),
                encoding="utf-8")
        counts = {qid.removeprefix("query_"): len(rows) for qid, rows in all_rows.items()}
        cv.save_json(data / "split_report.json", {
            "candidate_pool": {"complete": True, "source_count_by_query": counts,
                               "output_count_by_query": counts}})
        model = root / "encoder"
        model.mkdir()
        (model / "config.json").write_text("{}", encoding="utf-8")
        (model / "vocab.txt").write_text("test\n", encoding="utf-8")
        (model / "pytorch_model.bin").write_bytes(b"synthetic-not-real-model-weights")
        argv = ["--data_dir", str(data), "--model_name", str(model),
                "--output_dir", str(root / "seed43"), "--training_seed", "43"]
        args = repeat.build_parser().parse_args(argv)
        args.seed = args.training_seed
        groups, rows, sources = cv.load_inputs(data)
        folds = cv.make_folds(groups, 5, 42, 10, 10)
        scratch = root / "reference_folds"
        scratch.mkdir()
        split_hashes = {
            str(fold["fold_index"]): cv.calibration.sha256(
                cv.materialize_fold(scratch, fold, groups, rows, data / "cases.jsonl")
                / "split_manifest.json")
            for fold in folds}
        lexical = {expert: {
            qid: {row["case_id_b"]: float(row["label"]) for row in items}
            for qid, items in all_rows.items()} for expert in ("bm25", "tfidf", "charge")}
        lexical_path = root / "reference_lexical_scores.json"
        cv.save_json(lexical_path, {"reference_run_id": "fixture-seed42", "scores": lexical})
        keys = ("folds", "early_stop_queries", "calibration_queries", "seed", "epochs",
                "patience", "batch_size", "lr", "num_workers", "accumulation_steps",
                "model_name", "input_mode", "device", "no_amp", "alpha_step",
                "fusion_metric", "lexical_text_mode")
        settings = {key: getattr(args, key) for key in keys}
        settings["seed"] = 42
        content = {
            "experiment": repeat.EXPERIMENT, "reference_training_seed": 42, "split_seed": 42,
            "new_training_seeds": [43, 44], "query_count": 107, "pair_count": 10718,
            "reference_run_id": "fixture-seed42", "settings": settings,
            "core_model_config": repeat.core_config(cv.config_values(cv.model_config(args))),
            "source_sha256": {name: record["sha256"] for name, record in sources.items()},
            "folds": folds, "split_manifest_sha256": split_hashes,
            "original_code_sha256": {name: cv.calibration.sha256(ROOT / name) for name in cv.CODE_FILES},
            "lexical_scores_sha256": cv.calibration.sha256(lexical_path),
        }
        reference = {"reference_id": cv.object_hash(content), **content}
        cv.save_json(root / "reference_split.json", reference)
        return argv, reference

    def execute(self, root, argv):
        with patch.object(repeat, "ROOT", root), patch.object(cv, "select_configuration", fake_selection):
            with redirect_stdout(io.StringIO()):
                repeat.main(argv, backend_factory=FakeBackend)

    def test_actual_release_reference_and_original_core_config(self):
        reference = cv.calibration.read_json(ROOT / "reference_split.json")
        repeat.validate_reference(reference)
        args = repeat.build_parser().parse_args([
            "--data_dir", "unused", "--model_name", reference["settings"]["model_name"],
            "--output_dir", "unused", "--training_seed", "43"])
        args.seed = args.training_seed
        repeat.validate_settings(args, reference)
        self.assertEqual(0.15, reference["core_model_config"]["LAMBDA_ELEMENT_CL"])
        self.assertEqual(0.1, reference["core_model_config"]["LAMBDA_PATH_CL"])

    def test_dry_run_verifies_all_folds_without_training(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            argv, _ = self.fixture(root)
            FakeBackend.events = []
            self.execute(root, argv + ["--dry_run"])
            proof = cv.calibration.read_json(root / "seed43" / "data_preflight.json")
            self.assertTrue(proof["all_five_effective_folds_verified"])
            self.assertFalse(proof["model_loaded"])
            self.assertFalse(proof["training_performed"])
            self.assertEqual([], FakeBackend.events)
            self.assertFalse((root / "seed43" / "summary.json").exists())

    def test_two_training_seeds_preserve_roles_and_change_run_identity(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            argv, _ = self.fixture(root)
            self.execute(root, argv + ["--dry_run"])
            other = list(argv)
            other[other.index("--training_seed") + 1] = "44"
            other[other.index("--output_dir") + 1] = str(root / "seed44")
            self.execute(root, other + ["--dry_run"])
            first = cv.calibration.read_json(root / "seed43" / "manifest.json")
            second = cv.calibration.read_json(root / "seed44" / "manifest.json")
            self.assertEqual(first["folds"], second["folds"])
            self.assertEqual(first["reference_id"], second["reference_id"])
            self.assertEqual(first["settings"]["split_seed"], 42)
            self.assertEqual(first["model_config"]["SEED"], 43)
            self.assertEqual(second["model_config"]["SEED"], 44)
            self.assertNotEqual(first["run_id"], second["run_id"])
            for index in range(1, 6):
                self.assertEqual(
                    cv.calibration.sha256(root / "seed43" / f"fold_{index}" / "split_manifest.json"),
                    cv.calibration.sha256(root / "seed44" / f"fold_{index}" / "split_manifest.json"))

    def test_old_seed_argument_and_unplanned_seeds_are_rejected(self):
        base = ["--data_dir", "x", "--model_name", "x", "--output_dir", "x"]
        with redirect_stderr(io.StringIO()):
            for extra in (["--training_seed", "43", "--seed", "44"],
                          ["--training_seed", "42"], ["--training_seed", "45"],
                          ["--training_seed", "43", "--split_seed", "43"]):
                with self.assertRaises(SystemExit):
                    repeat.build_parser().parse_args(base + extra)

    def test_fixed_budget_cannot_change(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            argv, _ = self.fixture(root)
            for flag, value in (("--epochs", "9"), ("--batch_size", "128"),
                                ("--lr", "0.00003"), ("--patience", "4")):
                with self.assertRaisesRegex(ValueError, "Fixed setting changed"):
                    self.execute(root, argv + [flag, value, "--dry_run"])

    def test_replacing_the_encoder_family_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            argv, _ = self.fixture(root)
            argv[argv.index("--model_name") + 1] = str(root / "text2vec-base-chinese")
            with self.assertRaisesRegex(ValueError, "Expected the original"):
                self.execute(root, argv + ["--dry_run"])

    def test_cross_seed_resume_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            argv, _ = self.fixture(root)
            self.execute(root, argv + ["--dry_run"])
            argv[argv.index("--training_seed") + 1] = "44"
            with self.assertRaisesRegex(ValueError, "Resume refused"):
                self.execute(root, argv + ["--resume", "--dry_run"])

    def test_encoder_file_change_blocks_resume(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            argv, _ = self.fixture(root)
            self.execute(root, argv + ["--dry_run"])
            (root / "encoder" / "vocab.txt").write_text("changed", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Resume refused"):
                self.execute(root, argv + ["--resume", "--dry_run"])

    def test_source_byte_change_fails_before_output_or_training(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            argv, _ = self.fixture(root)
            with (root / "data" / "cases.jsonl").open("a", encoding="utf-8") as stream:
                stream.write("\n")
            with self.assertRaisesRegex(ValueError, "Original server input hashes differ"):
                self.execute(root, argv + ["--dry_run"])
            self.assertFalse((root / "seed43").exists())

    def test_reference_or_lexical_tampering_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            argv, reference = self.fixture(root)
            modified = copy.deepcopy(reference)
            modified["folds"][0]["roles"]["test"].reverse()
            cv.save_json(root / "reference_split.json", modified)
            with self.assertRaisesRegex(ValueError, "Reference content changed"):
                self.execute(root, argv + ["--dry_run"])
            cv.save_json(root / "reference_split.json", reference)
            cache = cv.calibration.read_json(root / "reference_lexical_scores.json")
            cache["scores"]["bm25"]["query_0"]["1"] = 999
            cv.save_json(root / "reference_lexical_scores.json", cache)
            with self.assertRaisesRegex(ValueError, "Frozen original lexical scores changed"):
                self.execute(root, argv + ["--dry_run"])

    def test_wrong_effective_fold_hash_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            argv, reference = self.fixture(root)
            reference["split_manifest_sha256"]["1"] = "0" * 64
            reference["reference_id"] = cv.object_hash(
                {k: v for k, v in reference.items() if k != "reference_id"})
            cv.save_json(root / "reference_split.json", reference)
            with self.assertRaisesRegex(ValueError, "Effective training/scoring inputs differ"):
                self.execute(root, argv + ["--dry_run"])

    def test_full_run_uses_training_seed_and_calibration_before_test(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            argv, _ = self.fixture(root)
            FakeBackend.events = []
            self.execute(root, argv)
            summary = cv.calibration.read_json(root / "seed43" / "summary.json")
            self.assertTrue(summary["complete"])
            self.assertEqual(107, summary["query_count"])
            self.assertEqual(43, summary["training_seed"])
            for index in range(1, 6):
                events = [entry[0] for entry in FakeBackend.events if entry[1] == index]
                self.assertEqual(["train", "calibration", "test", "close"], events)
                self.assertEqual(43, summary["folds"][index - 1]["provenance"]["training_seed"])
            FakeBackend.events = []
            self.execute(root, argv + ["--resume"])
            self.assertEqual([], FakeBackend.events)
            argv[argv.index("--training_seed") + 1] = "44"
            argv[argv.index("--output_dir") + 1] = str(root / "seed44")
            self.execute(root, argv)
            other = cv.calibration.read_json(root / "seed44" / "summary.json")
            self.assertTrue(other["complete"])
            self.assertEqual(44, other["training_seed"])
            self.assertTrue(all(event[2] == 44 for event in FakeBackend.events))

    def test_partial_run_is_incomplete_then_resume_completes_remaining_folds(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            argv, _ = self.fixture(root)
            self.execute(root, argv + ["--run_folds", "1"])
            summary = cv.calibration.read_json(root / "seed43" / "summary.json")
            self.assertFalse(summary["complete"])
            self.assertEqual(22, summary["query_count"])
            FakeBackend.events = []
            self.execute(root, argv + ["--resume"])
            summary = cv.calibration.read_json(root / "seed43" / "summary.json")
            self.assertTrue(summary["complete"])
            self.assertEqual([2, 3, 4, 5], [entry[1] for entry in FakeBackend.events
                                          if entry[0] == "train"])

    def test_completed_checkpoint_tampering_blocks_resume(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            argv, _ = self.fixture(root)
            self.execute(root, argv + ["--run_folds", "1"])
            (root / "seed43" / "fold_1" / "model" / "best.pt").write_bytes(b"changed checkpoint")
            with self.assertRaisesRegex(ValueError, "Completed artifact changed"):
                self.execute(root, argv + ["--resume"])

    def test_existing_output_requires_resume_and_resume_requires_manifest(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            argv, _ = self.fixture(root)
            with self.assertRaisesRegex(ValueError, "Cannot resume"):
                self.execute(root, argv + ["--resume", "--dry_run"])
            self.execute(root, argv + ["--dry_run"])
            with self.assertRaisesRegex(ValueError, "Run exists"):
                self.execute(root, argv + ["--dry_run"])

    def test_invalid_requested_fold_ids_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            argv, _ = self.fixture(root)
            for values in (["1", "1"], ["0"], ["6"]):
                with self.assertRaisesRegex(ValueError, "run_folds"):
                    self.execute(root, argv + ["--run_folds", *values, "--dry_run"])


if __name__ == "__main__":
    unittest.main()
