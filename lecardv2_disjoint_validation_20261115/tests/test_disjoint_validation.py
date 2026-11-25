import contextlib
import copy
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import run_lecardv2_disjoint_validation as runner


class FakeBackend:
    events = []

    def __init__(self, args, directory, provenance):
        self.directory, self.provenance = directory, provenance

    def train(self, resume):
        record = runner.calibration.read_json(self.directory / "split_manifest.json")
        roles = record["fold"]["roles"]
        training_ids = {row["case_id"] for row in runner.cv.case_rows(
            self.directory / "training_cases.jsonl")}
        assert not set(roles["calibration"] + roles["test"]) & training_ids
        model = self.directory / "model"
        model.mkdir()
        (model / "best.pt").write_bytes(runner.cv.object_hash(self.provenance).encode())
        self.events.append("train")
        return {"best_epoch": 0, "best_metric": "ndcg@10", "best_metric_value": 0.5}

    def score(self, role, groups):
        if role == "test":
            assert (self.directory / "calibration.json").exists()
        self.events.append(role)
        return {q: {cid: 0.9 if cid == "d_1" else 0.1 for cid, _, _ in items}
                for q, items in groups.items()}

    def close(self):
        self.events.append("close")


class DisjointValidationTests(unittest.TestCase):
    def fixture(self, root):
        data, model = root / "data", root / "pretrained"
        data.mkdir()
        model.mkdir()
        for name in ("config.json", "vocab.txt", "pytorch_model.bin"):
            (model / name).write_bytes(b"fixture")
        cases = [{"case_id": f"query_{i}", "raw_text": f"query {i}", "charges": []}
                 for i in range(800)]
        cases += [{"case_id": cid, "raw_text": cid, "charges": []} for cid in ("d_1", "d_2")]
        (data / "cases.jsonl").write_text(
            "\n".join(json.dumps(row) for row in cases) + "\n", encoding="utf-8")
        intervals = {"train": range(576), "val": range(576, 640), "test": range(640, 800)}
        cache = {"splits": {}}
        for split, indices in intervals.items():
            rows = [
                {"case_id_a": f"query_{i}", "case_id_b": cid, "label": int(cid == "d_1"),
                 "relevance": 3 if cid == "d_1" else 0, "sample_weight": 1.0,
                 "pair_type": "positive" if cid == "d_1" else "easy_negative"}
                for i in indices for cid in ("d_1", "d_2")]
            (data / f"{split}_pairs.jsonl").write_text(
                "\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
            cache["splits"][split] = {
                "bm25": {f"query_{i}": {"d_1": 0.3, "d_2": 0.8} for i in indices},
                "charge": {f"query_{i}": {"d_1": 0.8, "d_2": 0.3} for i in indices},
                "lse": {"discarded_historical_scores": "never used"},
            }
        cache_path = root / "cache.json"
        runner.cv.save_json(cache_path, cache)
        reference = runner.make_reference(data, cache_path)
        reference_path = root / "reference.json"
        runner.cv.save_json(reference_path, reference)
        args = runner.build_parser().parse_args([
            "--data_dir", str(data), "--score_cache", str(cache_path),
            "--reference_split", str(reference_path), "--model_name", str(model),
            "--output_dir", str(root / "run"), "--device", "cpu", "--epochs", "1"])
        groups, rows, cache, reference, sources, pretrained = runner.load_inputs(args)
        output, manifest = runner.prepare_run(args, groups, reference, sources, pretrained)
        return args, groups, rows, cache, reference, sources, pretrained, output, manifest

    def test_fixed_roles_model_config_and_original_source_hashes(self):
        with tempfile.TemporaryDirectory() as name:
            args, groups, _, _, reference, _, _, _, manifest = self.fixture(Path(name))
            roles = reference["fold"]["roles"]
            self.assertEqual({"train": 576, "early_stop": 32, "calibration": 32, "test": 160},
                             manifest["role_query_counts"])
            self.assertEqual(800, len(set.union(*(set(ids) for ids in roles.values()))))
            config = runner.model_config(args)
            self.assertEqual((1.0, 0.1, 0.1, 0.0, 0.0), (
                config.LAMBDA_RANKING, config.LAMBDA_MATCH, config.LAMBDA_CASE_CL,
                config.LAMBDA_ELEMENT_CL, config.LAMBDA_PATH_CL))
            self.assertEqual(1.0, config.POS_WEIGHT)
            self.assertEqual("full", config.NODE_INTERACTION)
            self.assertEqual("nodes", config.CASE_REPRESENTATION)
            self.assertEqual(set(groups), set.union(*(set(ids) for ids in roles.values())))

    def test_training_calibration_test_order_and_no_old_lse(self):
        with tempfile.TemporaryDirectory() as name, contextlib.redirect_stdout(io.StringIO()):
            args, groups, rows, cache, _, _, _, output, manifest = self.fixture(Path(name))
            FakeBackend.events = []
            result = runner.run_experiment(args, output, manifest, groups, rows, cache, FakeBackend)
            self.assertEqual(["train", "calibration", "test", "close"], FakeBackend.events)
            self.assertFalse(result["historical_lse_scores_used"])
            self.assertFalse(result["test_used_for_selection"])
            self.assertEqual(160, len(result["test_query_ids"]))
            saved = runner.calibration.read_json(output / "fold_1/calibration.json")
            self.assertNotIn("test_metrics", json.dumps(saved))
            self.assertEqual([21, 21, 231], [
                len(saved["methods"][method]["validation_grid"]) for method in runner.FUSIONS])
            test_scores = runner.calibration.read_json(output / "fold_1/test_scores.json")["scores"]
            self.assertTrue(all(v["d_1"] == 0.9 for v in test_scores["lse"].values()))
            self.assertEqual(3, len(result["equal_weight_families"]))
            self.assertEqual(1 / 3, result["equal_weight_families"][
                "fusion_bm25_charge_jaccard_model"]["weights"]["bm25"])
            before = runner.calibration.sha256(output / "fold_1/calibration.json")
            args.resume = True
            self.assertEqual(result, runner.run_experiment(
                args, output, manifest, groups, rows, cache, FakeBackend))
            self.assertEqual(before, runner.calibration.sha256(output / "fold_1/calibration.json"))
            self.assertEqual(["train", "calibration", "test", "close"], FakeBackend.events)

    def test_interrupted_test_reuses_frozen_training_and_calibration(self):
        class InterruptedBackend(FakeBackend):
            def score(self, role, groups):
                if role == "test":
                    raise RuntimeError("simulated test interruption")
                return super().score(role, groups)

        with tempfile.TemporaryDirectory() as name, contextlib.redirect_stdout(io.StringIO()):
            args, groups, rows, cache, _, _, _, output, manifest = self.fixture(Path(name))
            FakeBackend.events = []
            with self.assertRaisesRegex(RuntimeError, "simulated test"):
                runner.run_experiment(args, output, manifest, groups, rows, cache, InterruptedBackend)
            frozen = (output / "fold_1/calibration.json").read_bytes()
            args.resume = True
            runner.run_experiment(args, output, manifest, groups, rows, cache, FakeBackend)
            self.assertEqual(1, FakeBackend.events.count("train"))
            self.assertEqual(frozen, (output / "fold_1/calibration.json").read_bytes())

    def test_resume_rejects_modified_frozen_calibration_before_test_scoring(self):
        class InterruptedBackend(FakeBackend):
            def score(self, role, groups):
                if role == "test":
                    raise RuntimeError("simulated test interruption")
                return super().score(role, groups)

        with tempfile.TemporaryDirectory() as name, contextlib.redirect_stdout(io.StringIO()):
            args, groups, rows, cache, _, _, _, output, manifest = self.fixture(Path(name))
            FakeBackend.events = []
            with self.assertRaises(RuntimeError):
                runner.run_experiment(args, output, manifest, groups, rows, cache, InterruptedBackend)
            path = output / "fold_1/calibration.json"
            selection = runner.calibration.read_json(path)
            selection["selection"]["method"] = "model"
            runner.cv.save_json(path, selection)
            args.resume = True
            with self.assertRaisesRegex(ValueError, "Frozen calibration file"):
                runner.run_experiment(args, output, manifest, groups, rows, cache, FakeBackend)
            self.assertNotIn("test", FakeBackend.events)

    def test_changed_pretrained_model_settings_or_checkpoint_are_rejected(self):
        with tempfile.TemporaryDirectory() as name, contextlib.redirect_stdout(io.StringIO()):
            args, groups, rows, cache, reference, sources, pretrained, output, manifest = self.fixture(Path(name))
            args.resume = True
            args.epochs = 2
            with self.assertRaisesRegex(ValueError, "Resume refused"):
                runner.prepare_run(args, groups, reference, sources, pretrained)
            args.epochs = 1
            (Path(args.model_name) / "pytorch_model.bin").write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "Pretrained model changed"):
                runner.verify_inputs(manifest)
            runner.run_experiment(args, output, manifest, groups, rows, cache, FakeBackend)
            (output / "fold_1/model/best.pt").write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "artifact changed"):
                runner.run_experiment(args, output, manifest, groups, rows, cache, FakeBackend)

    def test_source_mutation_role_overlap_and_external_init_are_rejected(self):
        with tempfile.TemporaryDirectory() as name:
            args, groups, _, _, reference, _, _, _, _ = self.fixture(Path(name))
            original = copy.deepcopy(reference)
            reference["fold"]["roles"]["early_stop"][0] = reference["fold"]["roles"]["calibration"][0]
            reference["reference_id"] = runner.cv.object_hash(
                {k: v for k, v in reference.items() if k != "reference_id"})
            split_groups, _, _, hashes = runner.source_pairs(args.data_dir, args.score_cache)
            with self.assertRaisesRegex(ValueError, "overlapping query roles"):
                runner.validate_reference(reference, split_groups, hashes)
            runner.cv.save_json(args.reference_split, original)
            with (args.data_dir / "train_pairs.jsonl").open("a", encoding="utf-8") as stream:
                stream.write("\n")
            with self.assertRaisesRegex(ValueError, "source hashes"):
                runner.load_inputs(args)
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            runner.build_parser().parse_args([
                "--data_dir", "data", "--score_cache", "cache", "--output_dir", "run",
                "--model_name", "model", "--init_checkpoint", "old.pt"])

    def test_test_labels_do_not_modify_calibration_selection(self):
        groups = {"cal": [("d_1", 1, 3.0), ("d_2", 0, 0.0)]}
        scores = {e: {"cal": {"d_1": 0.8, "d_2": 0.2}} for e in ("bm25", "charge", "lse")}
        methods, selected = runner.calibration.calibrate(scores, groups, 0.05, "ndcg@10")
        before = copy.deepcopy((methods, selected))
        test_scores = {e: {"test": {"d_1": 0.1, "d_2": 0.9}} for e in scores}
        for labels in ((1, 0), (0, 1)):
            test_groups = {"test": [
                ("d_1", labels[0], 3.0 if labels[0] else 0.0),
                ("d_2", labels[1], 3.0 if labels[1] else 0.0)]}
            runner.evaluate_methods(methods, test_scores, test_groups)
            self.assertEqual(before, (methods, selected))

    def test_dry_run_does_not_load_or_train_model_and_resume_plan_is_exact(self):
        with tempfile.TemporaryDirectory() as name, contextlib.redirect_stdout(io.StringIO()):
            args, _, _, _, _, _, _, output, _ = self.fixture(Path(name))
            runner.main([
                "--data_dir", str(args.data_dir), "--score_cache", str(args.score_cache),
                "--reference_split", str(args.reference_split), "--model_name", args.model_name,
                "--output_dir", str(output), "--device", "cpu", "--epochs", "1",
                "--dry_run", "--resume"])
            self.assertTrue((output / "fold_1/split_manifest.json").exists())
            self.assertFalse((output / "fold_1/model").exists())
            self.assertFalse((output / "result.json").exists())


if __name__ == "__main__":
    unittest.main()
