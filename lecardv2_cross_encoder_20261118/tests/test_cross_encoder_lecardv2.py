"""Role, freezing, persistence and real-data checks without torch or a real model."""

import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import run_cross_encoder_lecardv2 as runner


class FakeBackend:
    events = []

    def __init__(self, args, directory, provenance):
        self.directory, self.provenance = directory, provenance

    def train(self):
        self.events.append("train")
        split = runner.read(self.directory / "split_manifest.json")
        train = runner.cv.calibration.load_pairs(self.directory / "train_pairs.jsonl")
        early = runner.cv.calibration.load_pairs(self.directory / "early_stop_pairs.jsonl")
        assert set(train) == set(split["fold"]["roles"]["train"])
        assert set(early) == set(split["fold"]["roles"]["early_stop"])
        assert not (set(train) | set(early)) & set(split["fold"]["roles"]["calibration"]
                                                + split["fold"]["roles"]["test"])
        model = self.directory / "best_model"
        model.mkdir()
        runner.save(model / "config.json", {"model_type": "bert"})
        (model / "model.safetensors").write_bytes(b"synthetic test weights; not a real model")
        info = {"best_epoch": 1, "best_metric": 1.0, "epochs_run": 1, "environment": {"fake": True}}
        runner.save(model / "cross_encoder_meta.json", {
            "run_provenance": self.provenance, "best_epoch": 1, "best_metric": 1.0})
        runner.save(self.directory / "history.json", {
            "run_provenance": self.provenance, "best_epoch": 1, "best_metric": 1.0,
            "history": [{"epoch": 1, "train_loss": 0.2,
                         "val_metrics": {"valid_query_count": 32, "ndcg@10": 1.0}}]})
        return info

    def score(self, role, groups):
        self.events.append(role)
        assert (self.directory / "training_complete.json").exists()
        assert role != "calibration"
        if role == "test":
            assert (self.directory.parent / "protocol_frozen.json").exists()
        return {q: {cid: float(rel > 0) for cid, _, rel in items} for q, items in groups.items()}

    def close(self):
        self.events.append("close")


class Contracts(unittest.TestCase):
    def fixture(self, root):
        data, model = root / "data", root / "model"
        data.mkdir()
        model.mkdir()
        runner.save(model / "config.json", {"model_type": "bert", "architectures": ["BertModel"]})
        (model / "pytorch_model.bin").write_bytes(b"synthetic initialization only")
        ids = [f"q_{i}" for i in range(800)]
        roles = {"train": ids[:576], "early_stop": ids[576:608],
                 "calibration": ids[608:640], "test": ids[640:]}
        groups = {q: [("d_1", 1, 3.0), ("d_2", 0, 0.0)] for q in ids}
        rows = {q: [{"case_id_a": q, "case_id_b": cid, "label": label, "relevance": rel}
                    for cid, label, rel in groups[q]] for q in ids}
        cases_rows = [{"case_id": q, "raw_text": q, "charges": ["label"]} for q in ids]
        cases_rows += [{"case_id": cid, "raw_text": cid, "charges": []} for cid in ("d_1", "d_2")]
        cases = data / "cases.jsonl"
        with cases.open("w", encoding="utf-8", newline="\n") as stream:
            stream.write("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in cases_rows))
        fold = {"fold_index": 1, "roles": roles}
        effective = {}
        for role, qs in roles.items():
            text = "".join(json.dumps(row, ensure_ascii=False) + "\n" for q in qs for row in rows[q])
            effective[f"{role}_pairs.jsonl"] = hashlib.sha256(text.encode("utf-8")).hexdigest()
        for name, use_roles in (("training_cases.jsonl", ("train", "early_stop")),
                                ("scoring_cases.jsonl", ("calibration", "test"))):
            needed = runner.cv.needed_cases(groups, [q for r in use_roles for q in roles[r]])
            text = "".join(json.dumps(row, ensure_ascii=False) + "\n"
                           for row in cases_rows if row["case_id"] in needed)
            effective[name] = hashlib.sha256(text.encode("utf-8")).hexdigest()
        split_record = {"fold": fold, "files": {key: effective[key] for key in sorted(effective)}}
        payload = json.dumps(split_record, ensure_ascii=False, indent=2) + "\n"
        digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()
        args = runner.build_parser().parse_args([
            "--data_dir", str(data), "--score_cache", str(root / "unused_cache.json"),
            "--model_name", str(model), "--output_dir", str(root / "output"), "--device", "cpu"])
        reference = {"run_id": "synthetic-reference", "reference_id": "synthetic-split", "fold": fold}
        plan = {"proposed_settings": {key: getattr(args, key) for key in runner.SETTING_NAMES},
                "training_policy": {"calibration_reserved_unused": True},
                "input_policy": "synthetic fixture only", "remaining_limits": [],
                "evidence_class": "synthetic test, not a research result"}
        sources = {"cases.jsonl": {"path": str(cases), "sha256": runner.sha(cases)}}
        return args, groups, rows, reference, plan, sources, digest

    def prepare(self, root):
        args, groups, rows, ref, plan, sources, digest = self.fixture(root)
        pins = {**runner.REFERENCE_PINS, "reference_effective_split.json": digest}
        with mock.patch.object(runner, "REFERENCE_PINS", pins):
            output, manifest = runner.prepare_run(args, groups, ref, plan, sources, 802)
        runner.locked.materialize_fold(output, manifest, ref["fold"], groups, rows,
                                       Path(sources["cases.jsonl"]["path"]))
        initial = runner.locked.initial_model_record(args, output, manifest)
        runner.save(output / "model_preflight.json", {
            "run_id": manifest["run_id"], "initial_model_sha256": initial["files_sha256"],
            "model_loaded": True, "environment": {"fake": True}})
        return args, groups, output, manifest, initial

    def test_roles_effective_data_and_unused_calibration(self):
        with tempfile.TemporaryDirectory() as directory:
            args, groups, output, manifest, _ = self.prepare(Path(directory))
            self.assertEqual({"train": 576, "early_stop": 32, "calibration": 32, "test": 160},
                             manifest["role_query_counts"])
            self.assertFalse(manifest["calibration_role_scored_or_used"])
            self.assertFalse(manifest["old_scores_used"])
            for role, qs in manifest["fold"]["roles"].items():
                actual = runner.cv.calibration.load_pairs(output / "fold_1" / f"{role}_pairs.jsonl")
                self.assertEqual(set(qs), set(actual))
            self.assertEqual(manifest["reference_split_sha256"]["1"],
                             runner.sha(output / "fold_1/split_manifest.json"))

    def test_training_then_early_stop_then_freeze_then_test(self):
        with tempfile.TemporaryDirectory() as directory:
            args, groups, output, manifest, initial = self.prepare(Path(directory))
            FakeBackend.events = []
            result = runner.run_experiment(args, output, manifest, groups, initial, FakeBackend)
            self.assertEqual(["train", "early_stop", "test", "close"], FakeBackend.events)
            self.assertEqual(160, result["query_count"])
            self.assertEqual(1.0, result["methods"]["cross_encoder"]["test_metrics"]["map"])
            self.assertFalse((output / "fold_1/calibration_scores.json").exists())
            frozen = runner.read(output / "protocol_frozen.json")
            self.assertTrue(frozen["calibration_unused"])
            self.assertTrue(frozen["fixed_before_test_scoring"])
            self.assertIn("fold_1/early_stop_scores.json", frozen["artifact_sha256"])
            self.assertIn("fold_1/best_model/model.safetensors", frozen["artifact_sha256"])

    def test_complete_resume_reuses_scores_without_backend(self):
        with tempfile.TemporaryDirectory() as directory:
            args, groups, output, manifest, initial = self.prepare(Path(directory))
            first = runner.run_experiment(args, output, manifest, groups, initial, FakeBackend)
            blocked = mock.Mock(side_effect=AssertionError("No new backend on complete resume"))
            second = runner.run_experiment(args, output, manifest, groups, initial, blocked)
            self.assertEqual(first, second)

    def test_partial_training_refused(self):
        with tempfile.TemporaryDirectory() as directory:
            args, groups, output, manifest, initial = self.prepare(Path(directory))
            runner.save(output / "fold_1/training_started.json", {"unfinished": True})
            with self.assertRaisesRegex(ValueError, "Partial training"):
                runner.run_experiment(args, output, manifest, groups, initial, FakeBackend)

    def test_completed_training_can_resume_scoring(self):
        with tempfile.TemporaryDirectory() as directory:
            args, groups, output, manifest, initial = self.prepare(Path(directory))
            original = FakeBackend.score

            def interrupted(backend, role, subset):
                if role == "test":
                    raise RuntimeError("synthetic interruption before test cache")
                return original(backend, role, subset)

            with mock.patch.object(FakeBackend, "score", interrupted), self.assertRaises(RuntimeError):
                runner.run_experiment(args, output, manifest, groups, initial, FakeBackend)
            self.assertTrue((output / "fold_1/training_complete.json").exists())
            FakeBackend.events = []
            runner.run_experiment(args, output, manifest, groups, initial, FakeBackend)
            self.assertEqual(["test", "close"], FakeBackend.events)

    def test_score_candidates_qrels_and_frozen_records_tampering_rejected(self):
        for field in ("candidate", "qrel", "freeze"):
            with self.subTest(field=field), tempfile.TemporaryDirectory() as directory:
                args, groups, output, manifest, initial = self.prepare(Path(directory))
                runner.run_experiment(args, output, manifest, groups, initial, FakeBackend)
                path = output / ("protocol_frozen.json" if field == "freeze" else "fold_1/test_scores.json")
                value = runner.read(path)
                if field == "freeze":
                    value["calibration_unused"] = False
                elif field == "candidate":
                    value["score_record"]["scores"]["q_640"].pop("d_1")
                else:
                    value["score_record"]["qrels"]["q_640"][0]["relevance"] = 0
                runner.save(path, value)
                with self.assertRaises(ValueError):
                    runner.run_experiment(args, output, manifest, groups, initial, FakeBackend)

    def test_changed_initial_model_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            args, groups, output, manifest, initial = self.prepare(Path(directory))
            runner.run_experiment(args, output, manifest, groups, initial, FakeBackend)
            (Path(args.model_name) / "pytorch_model.bin").write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "Initial model files"):
                runner.run_experiment(args, output, manifest, groups, initial, FakeBackend)

    def test_history_best_epoch_and_full64_early_stop_rejected(self):
        for change in ("epoch", "full64", "nonfinite"):
            with self.subTest(change=change), tempfile.TemporaryDirectory() as directory:
                args, groups, output, manifest, initial = self.prepare(Path(directory))
                result = runner.run_experiment(args, output, manifest, groups, initial, FakeBackend)
                path = output / "fold_1/history.json"
                history = runner.read(path)
                if change == "epoch":
                    history["best_epoch"] = 2
                elif change == "full64":
                    history["history"][0]["val_metrics"]["valid_query_count"] = 64
                else:
                    history["history"][0]["val_metrics"]["ndcg@10"] = 1.1
                runner.save(path, history)
                with self.assertRaises(ValueError):
                    runner.verify_history(output / "fold_1", result["provenance"], result["training"], args)

    def test_manifest_changed_batch_or_resume_flags_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            args, groups, rows, ref, plan, sources, digest = self.fixture(Path(directory))
            with mock.patch.object(runner, "REFERENCE_PINS", {
                    **runner.REFERENCE_PINS, "reference_effective_split.json": digest}):
                runner.prepare_run(args, groups, ref, plan, sources, 802)
                with self.assertRaisesRegex(ValueError, "--resume"):
                    runner.prepare_run(args, groups, ref, plan, sources, 802)
                args.resume = True
                args.batch_size = 4
                with self.assertRaisesRegex(ValueError, "Resume refused"):
                    runner.prepare_run(args, groups, ref, plan, sources, 802)

    def test_loading_only_allows_new_classifier_head(self):
        runner.validate_loading({"missing_keys": ["classifier.weight", "classifier.bias"]})
        for info in ({"missing_keys": ["bert.encoder.layer.0.weight"]},
                     {"mismatched_keys": [("bert.embeddings.weight", [2], [3])]},
                     {"error_msgs": ["bad checkpoint"]}):
            with self.assertRaises(ValueError):
                runner.validate_loading(info)

    def test_path_input_policy_and_invalid_optimizer_rejected(self):
        for change in ("path", "tokens", "seed", "lr"):
            with self.subTest(change=change), tempfile.TemporaryDirectory() as directory:
                args, *_ = self.fixture(Path(directory))
                if change == "path":
                    args.output_dir = args.data_dir / "output"
                elif change == "tokens":
                    args.max_length = 256
                elif change == "seed":
                    args.seed = 43
                else:
                    args.lr = float("nan")
                with self.assertRaises(ValueError):
                    runner.validate_args(args)

    def test_mutated_source_rejected_before_training(self):
        with tempfile.TemporaryDirectory() as directory:
            args, groups, output, manifest, initial = self.prepare(Path(directory))
            Path(manifest["sources"]["cases.jsonl"]["path"]).write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "Source files"):
                runner.run_experiment(args, output, manifest, groups, initial, FakeBackend)

    def test_no_overwrite_existing_nonempty_output(self):
        with tempfile.TemporaryDirectory() as directory:
            args, groups, rows, ref, plan, sources, _ = self.fixture(Path(directory))
            args.output_dir.mkdir()
            (args.output_dir / "unrelated.txt").write_text("preserve", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "nonempty"):
                runner.prepare_run(args, groups, ref, plan, sources, 802)

    def test_help_needs_no_torch(self):
        process = subprocess.run([sys.executable, "-X", "utf8", "-B",
                                  str(ROOT / "run_cross_encoder_lecardv2.py"), "--help"],
                                 capture_output=True, text=True, encoding="utf-8", timeout=30)
        self.assertEqual(0, process.returncode, process.stderr)
        self.assertIn("--check_model", process.stdout)
        self.assertNotIn("--run_folds", process.stdout)

    def test_real_preflight_source_and_effective_split_bytes(self):
        preflight = ROOT.parent / "tmp/lecardv2_cross_encoder_data_preflight_20261118"
        manifest = runner.read(preflight / "manifest.json")
        data = runner.read(preflight / "data_preflight.json")
        self.assertTrue(data["data_and_roles_verified"])
        self.assertEqual(55992, data["original_case_count"])
        self.assertFalse(data["model_loaded"])
        self.assertFalse(data["gpu_checked"])
        self.assertFalse((preflight / "result.json").exists())
        self.assertEqual(79840, sum(manifest["role_pair_counts"].values()))
        self.assertTrue(manifest["settings_match_proposed_except_path_device"])
        self.assertEqual(runner.REFERENCE_PINS["reference_effective_split.json"],
                         runner.sha(preflight / "fold_1/split_manifest.json"))
        runner.verify_sources(manifest)
        for name, digest in runner.read(ROOT / "reference_effective_split.json")["files"].items():
            self.assertEqual(digest, runner.sha(preflight / "fold_1" / name))


if __name__ == "__main__":
    unittest.main()
