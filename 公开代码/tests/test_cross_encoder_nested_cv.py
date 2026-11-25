"""Locked-fold cross-encoder contracts, without a pretrained model or GPU."""

import copy
import hashlib
import json
import statistics
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import run_cross_encoder_nested_cv as runner
import test_nested_cv as fixtures


class FakeBackend:
    events = []

    def __init__(self, args, directory, provenance):
        self.directory, self.provenance = directory, provenance

    def train(self):
        roles = runner.read_json(self.directory / "split_manifest.json")["fold"]["roles"]
        train = runner.cv.calibration.load_pairs(self.directory / "train_pairs.jsonl")
        early = runner.cv.calibration.load_pairs(self.directory / "early_stop_pairs.jsonl")
        assert set(train) == set(roles["train"])
        assert set(early) == set(roles["early_stop"])
        assert not (set(train) | set(early)) & set(roles["test"] + roles["calibration"])
        self.events.append(("train", self.provenance["fold_index"]))
        model = self.directory / "best_model"
        model.mkdir()
        runner.save_json(model / "config.json", {"model_type": "bert"})
        (model / "model.safetensors").write_bytes(
            runner.cv.object_hash(self.provenance).encode("ascii"))
        runner.save_json(model / "cross_encoder_meta.json", {"run_provenance": self.provenance})
        runner.save_json(self.directory / "history.json", {
            "run_provenance": self.provenance, "history": [{"epoch": 1, "val_ndcg10": 1.0}],
        })
        return {"best_epoch": 1, "best_metric": 1.0, "epochs_run": 1}

    def score(self, role, groups):
        assert (self.directory / "training_complete.json").exists()
        assert role != "calibration"
        self.events.append((role, self.provenance["fold_index"], sorted(groups)))
        return {q: {cid: 1.0 if cid == "1" else 0.0 for cid, _, _ in items}
                for q, items in groups.items()}

    def close(self):
        self.events.append(("close", self.provenance["fold_index"]))


class CrossEncoderCVTests(unittest.TestCase):
    def fixture(self, root):
        old_args, groups, rows, sources, old_output, reference, _ = fixtures.NestedCVTests().fixture(root)
        records = []
        for fold in reference["folds"]:
            folder = runner.cv.materialize_fold(
                old_output, fold, groups, rows, old_args.data_dir / "cases.jsonl")
            # Independent legacy materializer with the server's newline convention.
            files = {
                name: hashlib.sha256((folder / name).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
                for name in sorted(runner.SPLIT_FILES)
            }
            record = {"fold": fold, "files": files}
            digest = hashlib.sha256(
                (json.dumps(record, ensure_ascii=False, indent=2) + "\n").encode("utf-8")).hexdigest()
            records.append({
                "provenance": {"run_id": reference["run_id"], "fold_index": fold["fold_index"],
                               "split_manifest_sha256": digest},
                "test_query_ids": fold["roles"]["test"],
            })
        runner.save_json(old_output / "summary.json", {
            "protocol": runner.cv.PROTOCOL, "run_id": reference["run_id"], "complete": True,
            "query_count": len(groups), "completed_folds": len(records), "folds": records,
        })
        model = root / "initial_model"
        model.mkdir()
        runner.save_json(model / "config.json", {"model_type": "bert"})
        (model / "model.safetensors").write_bytes(b"test-only initial weights")
        args = runner.build_parser().parse_args([
            "--data_dir", str(old_args.data_dir), "--fold_manifest", str(old_output / "manifest.json"),
            "--reference_summary", str(old_output / "summary.json"),
            "--model_name", str(model), "--output_dir", str(root / "cross_encoder"),
            "--device", "cpu", "--epochs", "2",
        ])
        return args, groups, rows, sources

    def prepare(self, args, groups, rows, sources):
        output, manifest = runner.prepare_run(args, groups, sources)
        for fold in manifest["folds"]:
            runner.materialize_fold(output, manifest, fold, groups, rows, args.data_dir / "cases.jsonl")
        model = runner.initial_model_record(args, output, manifest)
        return output, manifest, model

    def test_exact_roles_and_effective_data_without_generating_new_folds(self):
        with tempfile.TemporaryDirectory() as directory:
            args, groups, rows, sources = self.fixture(Path(directory))
            with mock.patch.object(runner.cv, "make_folds", side_effect=AssertionError("No resplitting")):
                output, manifest, _ = self.prepare(args, groups, rows, sources)
            ref = runner.read_json(args.fold_manifest)
            self.assertEqual(ref["folds"], manifest["folds"])
            for fold in manifest["folds"]:
                folder = output / f"fold_{fold['fold_index']}"
                self.assertEqual(manifest["reference_split_sha256"][str(fold["fold_index"])],
                                 runner.sha256(folder / "split_manifest.json"))
                for role in runner.cv.ROLES:
                    actual = runner.cv.calibration.load_pairs(folder / f"{role}_pairs.jsonl")
                    self.assertEqual(set(actual), set(fold["roles"][role]))

    def test_windows_transfers_are_accepted_but_real_case_changes_are_not(self):
        for alter_content in (False, True):
            with self.subTest(alter_content=alter_content), tempfile.TemporaryDirectory() as directory:
                args, groups, rows, _ = self.fixture(Path(directory))
                path = args.data_dir / "cases.jsonl"
                text = path.read_text(encoding="utf-8")
                if alter_content:
                    text = text.replace("query 0", "altered fact")
                path.write_bytes(text.replace("\n", "\r\n").encode("utf-8"))
                groups, rows, sources = runner.cv.load_inputs(args.data_dir)
                output, manifest = runner.prepare_run(args, groups, sources)
                if alter_content:
                    with self.assertRaisesRegex(ValueError, "Effective data differs"):
                        runner.materialize_fold(output, manifest, manifest["folds"][0],
                                                groups, rows, args.data_dir / "cases.jsonl")
                else:
                    for fold in manifest["folds"]:
                        runner.materialize_fold(output, manifest, fold, groups, rows,
                                                args.data_dir / "cases.jsonl")

    def test_reference_hash_incomplete_summary_and_query_mismatch_rejected(self):
        for field in ("run_id", "complete", "queries"):
            with self.subTest(field=field), tempfile.TemporaryDirectory() as directory:
                args, groups, rows, sources = self.fixture(Path(directory))
                summary = runner.read_json(args.reference_summary)
                if field == "run_id":
                    summary["run_id"] = "other"
                elif field == "complete":
                    summary["complete"] = False
                else:
                    summary["folds"][0]["test_query_ids"] = ["wrong"]
                runner.save_json(args.reference_summary, summary)
                with self.assertRaises(ValueError):
                    runner.prepare_run(args, groups, sources)

    def test_completed_folds_produce_scores_qrels_and_sample_sd(self):
        with tempfile.TemporaryDirectory() as directory:
            args, groups, rows, sources = self.fixture(Path(directory))
            output, manifest, model = self.prepare(args, groups, rows, sources)
            FakeBackend.events = []
            results = [runner.run_fold(args, output, manifest, fold, groups, model, FakeBackend)
                       for fold in manifest["folds"]]
            summary = runner.aggregate_results(manifest, results)
            self.assertTrue(summary["complete"])
            self.assertEqual(15, summary["query_count"])
            self.assertEqual(0.0, summary["summary"]["cross_encoder"]["map"]["fold_std"])
            for fold in manifest["folds"]:
                index = fold["fold_index"]
                events = [e[0] for e in FakeBackend.events if e[1] == index]
                self.assertEqual(["train", "early_stop", "test", "close"], events)
                score_path = output / f"fold_{index}" / "test_scores.json"
                scores = runner.read_json(score_path)
                self.assertEqual(set(fold["roles"]["test"]), set(scores["scores"]))
                self.assertEqual(set(scores["scores"]), set(scores["qrels"]))
                self.assertEqual(runner.cv.evaluation.SCORE_TIE_POLICY, scores["tie_policy"])
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                runner.aggregate_results(manifest, results + results[:1])
            altered = copy.deepcopy(results)
            for i, result in enumerate(altered):
                block = result["methods"]["cross_encoder"]
                for metric in runner.cv.calibration.MAIN_METRICS:
                    for row in block["test_per_query_metrics"].values():
                        row[metric] = (i + 1) / 4
                    block["test_metrics"][metric] = (i + 1) / 4
            stats = runner.aggregate_results(manifest, altered)["summary"]["cross_encoder"]["map"]
            self.assertAlmostEqual(statistics.stdev([0.25, 0.5, 0.75]), stats["fold_std"])

    def test_partial_fold_summary_is_not_complete(self):
        with tempfile.TemporaryDirectory() as directory:
            args, groups, rows, sources = self.fixture(Path(directory))
            output, manifest, model = self.prepare(args, groups, rows, sources)
            result = runner.run_fold(args, output, manifest, manifest["folds"][0],
                                     groups, model, FakeBackend)
            summary = runner.aggregate_results(manifest, [result])
            self.assertFalse(summary["complete"])
            self.assertIsNone(summary["summary"]["cross_encoder"]["map"]["fold_std"])

    def test_resume_reuses_completed_fold_and_detects_changed_model(self):
        with tempfile.TemporaryDirectory() as directory:
            args, groups, rows, sources = self.fixture(Path(directory))
            output, manifest, model = self.prepare(args, groups, rows, sources)
            FakeBackend.events = []
            fold = manifest["folds"][0]
            result = runner.run_fold(args, output, manifest, fold, groups, model, FakeBackend)
            events = copy.deepcopy(FakeBackend.events)
            args.resume = True
            self.assertEqual(manifest, runner.prepare_run(args, groups, sources)[1])
            self.assertEqual(result, runner.run_fold(args, output, manifest, fold, groups, model, FakeBackend))
            self.assertEqual(events, FakeBackend.events)
            (output / "fold_1" / "best_model" / "model.safetensors").write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "Artifact changed"):
                runner.run_fold(args, output, manifest, fold, groups, model, FakeBackend)

    def test_resume_after_test_failure_does_not_retrain(self):
        class Interrupted(FakeBackend):
            def score(self, role, groups):
                if role == "test":
                    raise RuntimeError("test interrupted")
                return super().score(role, groups)

        with tempfile.TemporaryDirectory() as directory:
            args, groups, rows, sources = self.fixture(Path(directory))
            output, manifest, model = self.prepare(args, groups, rows, sources)
            fold = manifest["folds"][0]
            FakeBackend.events = []
            with self.assertRaisesRegex(RuntimeError, "test interrupted"):
                runner.run_fold(args, output, manifest, fold, groups, model, Interrupted)
            args.resume = True
            runner.run_fold(args, output, manifest, fold, groups, model, FakeBackend)
            self.assertEqual(1, sum(e[0] == "train" for e in FakeBackend.events))

    def test_partial_training_is_not_silently_restarted_or_reused(self):
        class Interrupted(FakeBackend):
            def train(self):
                raise RuntimeError("train interrupted")

        with tempfile.TemporaryDirectory() as directory:
            args, groups, rows, sources = self.fixture(Path(directory))
            output, manifest, model = self.prepare(args, groups, rows, sources)
            fold = manifest["folds"][0]
            with self.assertRaises(RuntimeError):
                runner.run_fold(args, output, manifest, fold, groups, model, Interrupted)
            args.resume = True
            with self.assertRaisesRegex(ValueError, "Partial training"):
                runner.run_fold(args, output, manifest, fold, groups, model, FakeBackend)

    def test_validation_drift_stops_before_test(self):
        class Drift(FakeBackend):
            def score(self, role, groups):
                values = super().score(role, groups)
                return {q: {cid: -s for cid, s in items.items()} for q, items in values.items()}

        with tempfile.TemporaryDirectory() as directory:
            args, groups, rows, sources = self.fixture(Path(directory))
            output, manifest, model = self.prepare(args, groups, rows, sources)
            FakeBackend.events = []
            with self.assertRaisesRegex(ValueError, "validation metric"):
                runner.run_fold(args, output, manifest, manifest["folds"][0], groups, model, Drift)
            self.assertNotIn("test", [e[0] for e in FakeBackend.events])

    def test_input_scores_and_source_guards(self):
        groups = {"q": [("d", 1, 3.0)]}
        for scores in ({}, {"q": {}}, {"q": {"d": float("nan")}}, {"q": {"d": True}}):
            with self.assertRaises(ValueError):
                runner.score_record(scores, groups, {}, "test")
        with tempfile.TemporaryDirectory() as directory:
            args, groups, rows, sources = self.fixture(Path(directory))
            output, manifest, model = self.prepare(args, groups, rows, sources)
            (Path(args.model_name) / "model.safetensors").write_bytes(b"modified initial model")
            with self.assertRaisesRegex(ValueError, "Initial model files changed"):
                runner.initial_model_record(args, output, manifest)
            runner.save_json(Path(args.model_name) / "cross_encoder_meta.json", {})
            with self.assertRaisesRegex(ValueError, "old fine-tuned"):
                runner.initial_model_record(args, output, manifest)
            with self.assertRaisesRegex(ValueError, "escapes"):
                runner.verify_artifacts(output, {"../outside": "fake"})

    def test_resume_settings_run_fold_ids_and_data_tampering_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            args, groups, rows, sources = self.fixture(Path(directory))
            output, manifest, _ = self.prepare(args, groups, rows, sources)
            with self.assertRaisesRegex(ValueError, "Run exists"):
                runner.prepare_run(args, groups, sources)
            args.resume, args.lr = True, 1e-3
            with self.assertRaisesRegex(ValueError, "Resume refused"):
                runner.prepare_run(args, groups, sources)
            args.lr, args.run_folds = 2e-5, [1, 1]
            with self.assertRaisesRegex(ValueError, "distinct"):
                runner.prepare_run(args, groups, sources)
            (output / "fold_1" / "train_pairs.jsonl").write_text("altered", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Fold data changed"):
                runner.materialize_fold(output, manifest, manifest["folds"][0],
                                        groups, rows, args.data_dir / "cases.jsonl")

    def test_dry_run_does_not_import_torch_or_open_initial_model(self):
        with tempfile.TemporaryDirectory() as directory:
            args, _, _, _ = self.fixture(Path(directory))
            argv = [
                "--data_dir", str(args.data_dir), "--fold_manifest", str(args.fold_manifest),
                "--reference_summary", str(args.reference_summary), "--model_name",
                str(Path(directory) / "not_installed"), "--output_dir", str(args.output_dir), "--dry_run",
            ]
            code = ("import sys; import run_cross_encoder_nested_cv as r; "
                    "r.main(sys.argv[1:]); "
                    "assert 'torch' not in sys.modules; assert 'transformers' not in sys.modules")
            result = subprocess.run(
                [sys.executable, "-B", "-X", "utf8", "-c", code, *argv], cwd=ROOT,
                capture_output=True, text=True, encoding="utf-8", timeout=45)
            self.assertEqual(0, result.returncode, result.stdout + result.stderr)
            preflight = runner.read_json(args.output_dir / "preflight.json")
            self.assertTrue(preflight["all_reference_split_hashes_match"])
            self.assertFalse(preflight["training_started"])
            self.assertFalse((args.output_dir / "initial_model.json").exists())


if __name__ == "__main__":
    unittest.main()
