import ast
import copy
import io
import json
import math
import sys
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from types import SimpleNamespace


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import run_lecard_nested_cv as cv


class FakeBackend:
    events = []

    def __init__(self, args, directory, provenance):
        self.directory, self.provenance = directory, provenance

    def train(self, resume):
        record = cv.calibration.read_json(self.directory / "split_manifest.json")
        roles = record["fold"]["roles"]
        train_cases = {row["case_id"] for row in cv.case_rows(self.directory / "training_cases.jsonl")}
        assert not (train_cases & set(roles["test"] + roles["calibration"]))
        assert set(roles["train"] + roles["early_stop"]) <= train_cases
        model = self.directory / "model"
        model.mkdir()
        (model / "best.pt").write_bytes(cv.object_hash(self.provenance).encode())
        self.events.append(("train", self.provenance["fold_index"], resume))
        return {"best_epoch": 0, "best_metric": "ndcg@10", "best_metric_value": 0.5}

    def score(self, role, groups):
        if role == "test":
            assert (self.directory / "calibration.json").exists()
        self.events.append((role, self.provenance["fold_index"], tuple(sorted(groups))))
        return {q: {d: 0.8 if d == "1" else 0.2 for d, _, _ in items}
                for q, items in groups.items()}

    def close(self):
        self.events.append(("close", self.provenance["fold_index"]))


class NestedCVTests(unittest.TestCase):
    def fixture(self, root):
        data = root / "data"
        data.mkdir()
        count = 15
        cases = [{"case_id": f"query_{i}", "raw_text": f"query {i}", "charges": []}
                 for i in range(count)]
        cases += [{"case_id": str(i), "raw_text": f"case {i}", "charges": []} for i in (1, 2)]
        (data / "cases.jsonl").write_text(
            "\n".join(json.dumps(row) for row in cases) + "\n", encoding="utf-8")
        for offset, split in enumerate(("train", "val", "test")):
            rows = [
                {"case_id_a": f"query_{i}", "case_id_b": str(d), "label": int(d == 1),
                 "relevance": 3 if d == 1 else 0, "source": "fixture", "sample_weight": 1.0}
                for i in range(offset, count, 3) for d in (1, 2)
            ]
            (data / f"{split}_pairs.jsonl").write_text(
                "\n".join(json.dumps(row) for row in rows), encoding="utf-8")
        counts = {str(i): 2 for i in range(count)}
        cv.save_json(data / "split_report.json", {
            "candidate_pool": {"complete": True, "source_count_by_query": counts,
                               "output_count_by_query": counts},
        })
        args = cv.build_parser().parse_args([
            "--data_dir", str(data), "--output_dir", str(root / "run"), "--folds", "3",
            "--early_stop_queries", "2", "--calibration_queries", "2",
            "--epochs", "1", "--alpha_step", "0.5", "--device", "cpu",
        ])
        groups, original, sources = cv.load_inputs(data)
        output, manifest = cv.prepare_run(args, groups, sources)
        lexical = {
            expert: {q: {d: (1.0 if d == "1" else 0.0) for d, _, _ in items}
                     for q, items in groups.items()}
            for expert in ("bm25", "tfidf", "charge")
        }
        return args, groups, original, sources, output, manifest, lexical

    def test_107_queries_have_four_disjoint_roles_and_complete_outer_coverage(self):
        ids = [f"query_{i}" for i in range(107)]
        folds = cv.make_folds(ids, 5, 42, 10, 10)
        self.assertEqual(folds, cv.make_folds(list(reversed(ids)), 5, 42, 10, 10))
        self.assertEqual([22, 22, 21, 21, 21], [len(f["roles"]["test"]) for f in folds])
        self.assertEqual([65, 65, 66, 66, 66], [len(f["roles"]["train"]) for f in folds])
        self.assertTrue(any("query_0" in f["roles"]["test"] for f in folds))
        broken = copy.deepcopy(folds)
        broken[0]["roles"]["train"].append(broken[0]["roles"]["test"][0])
        with self.assertRaises(ValueError):
            cv.validate_folds(broken, set(ids))
        with self.assertRaises(ValueError):
            cv.make_folds(ids[:8], 5, 42, 10, 10)

    def test_all_three_folds_complete_with_separate_checkpoints_and_no_test_grid(self):
        with tempfile.TemporaryDirectory() as directory:
            args, groups, original, _, output, manifest, lexical = self.fixture(Path(directory))
            FakeBackend.events = []
            results = [cv.run_fold(args, output, manifest, fold, groups, original, lexical, FakeBackend)
                       for fold in manifest["folds"]]
            summary = cv.aggregate_results(manifest, results)
            self.assertTrue(summary["complete"])
            self.assertEqual(15, summary["query_count"])
            self.assertEqual(3, len({r["artifact_sha256"]["model/best.pt"] for r in results}))
            for fold in manifest["folds"]:
                index = fold["fold_index"]
                path = output / f"fold_{index}"
                choices = cv.calibration.read_json(path / "calibration.json")["selection"]
                self.assertNotIn("test_metrics", json.dumps(choices))
                self.assertFalse(choices["uses_test_results"])
                roles = [event[0] for event in FakeBackend.events if event[1] == index]
                self.assertEqual(["train", "calibration", "test", "close"], roles)
                for role in cv.ROLES:
                    rows = list(cv.case_rows(path / f"{role}_pairs.jsonl"))
                    self.assertEqual(2 * len(fold["roles"][role]), len(rows))
                    self.assertTrue(all(row["sample_weight"] == 1.0 for row in rows))
            self.assertEqual(0.0, summary["summary"]["model"]["map"]["fold_std"])
            with self.assertRaises(ValueError):
                cv.aggregate_results(manifest, [results[0], results[0]])

    def test_resume_skips_completed_training_and_detects_checkpoint_changes(self):
        with tempfile.TemporaryDirectory() as directory:
            args, groups, original, _, output, manifest, lexical = self.fixture(Path(directory))
            fold = manifest["folds"][0]
            FakeBackend.events = []
            result = cv.run_fold(args, output, manifest, fold, groups, original, lexical, FakeBackend)
            events = copy.deepcopy(FakeBackend.events)
            args.resume = True
            self.assertEqual(result, cv.run_fold(args, output, manifest, fold, groups, original, lexical, FakeBackend))
            self.assertEqual(events, FakeBackend.events)
            (output / "fold_1" / "model" / "best.pt").write_bytes(b"different checkpoint")
            with self.assertRaisesRegex(ValueError, "artifact changed"):
                cv.run_fold(args, output, manifest, fold, groups, original, lexical, FakeBackend)

    def test_resume_after_test_scoring_failure_reuses_training_and_frozen_calibration(self):
        class InterruptedBackend(FakeBackend):
            def score(self, role, groups):
                if role == "test":
                    raise RuntimeError("simulated interruption")
                return super().score(role, groups)

        with tempfile.TemporaryDirectory() as directory:
            args, groups, original, _, output, manifest, lexical = self.fixture(Path(directory))
            fold = manifest["folds"][0]
            FakeBackend.events = []
            with self.assertRaisesRegex(RuntimeError, "simulated"):
                cv.run_fold(args, output, manifest, fold, groups, original, lexical, InterruptedBackend)
            choices = (output / "fold_1" / "calibration.json").read_bytes()
            args.resume = True
            cv.run_fold(args, output, manifest, fold, groups, original, lexical, FakeBackend)
            self.assertEqual(1, sum(event[0] == "train" for event in FakeBackend.events))
            self.assertEqual(choices, (output / "fold_1" / "calibration.json").read_bytes())

    def test_resume_rejects_changed_settings_and_fold_files(self):
        with tempfile.TemporaryDirectory() as directory:
            args, groups, original, sources, output, manifest, _ = self.fixture(Path(directory))
            with self.assertRaisesRegex(ValueError, "Run exists"):
                cv.prepare_run(args, groups, sources)
            args.resume = True
            self.assertEqual(manifest, cv.prepare_run(args, groups, sources)[1])
            args.epochs = 2
            with self.assertRaisesRegex(ValueError, "Resume refused"):
                cv.prepare_run(args, groups, sources)
            folder = cv.materialize_fold(output, manifest["folds"][0], groups, original, args.data_dir / "cases.jsonl")
            (folder / "train_pairs.jsonl").write_text("changed", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Fold file changed"):
                cv.materialize_fold(output, manifest["folds"][0], groups, original, args.data_dir / "cases.jsonl")

    def test_calibration_is_independent_of_test_scores_and_labels(self):
        groups = {"cal": [("1", 1, 3.0), ("2", 0, 0.0)]}
        scores = {name: {"cal": {"1": 0.7, "2": 0.1}} for name in ("bm25", "tfidf", "charge", "lse")}
        selected = cv.select_configuration(scores, groups, 0.5, "ndcg@10")
        frozen = copy.deepcopy(selected)
        test_scores = {name: {"test": {"1": 0.0, "2": 1.0}} for name in scores}
        cv.evaluate_frozen(selected, test_scores, {"test": [("1", 1, 3.0), ("2", 0, 0.0)]})
        cv.evaluate_frozen(selected, test_scores, {"test": [("1", 0, 0.0), ("2", 1, 3.0)]})
        self.assertEqual(frozen, selected)
        self.assertEqual("bm25", selected["lexical_backbone"])
        for step in (0, math.nan, -0.1):
            with self.assertRaises(ValueError):
                cv.select_configuration(scores, groups, step, "ndcg@10")
        broken = copy.deepcopy(scores)
        broken["tfidf"]["cal"]["1"] = math.nan
        with self.assertRaises(ValueError):
            cv.select_configuration(broken, groups, 0.5, "ndcg@10")

    def test_input_checks_reject_capped_or_missing_candidate_pools(self):
        with tempfile.TemporaryDirectory() as directory:
            args, *_ = self.fixture(Path(directory))
            report_path = args.data_dir / "split_report.json"
            report = cv.calibration.read_json(report_path)
            report["candidate_pool"]["complete"] = False
            cv.save_json(report_path, report)
            with self.assertRaisesRegex(ValueError, "full-pool"):
                cv.load_inputs(args.data_dir)
            report["candidate_pool"]["complete"] = True
            report["candidate_pool"]["source_count_by_query"]["0"] = 3
            cv.save_json(report_path, report)
            with self.assertRaisesRegex(ValueError, "counts differ"):
                cv.load_inputs(args.data_dir)

    def test_legacy_single_checkpoint_kfold_is_blocked(self):
        with self.assertRaisesRegex(ValueError, "single trained checkpoint"):
            cv.evaluation.run_kfold_eval(SimpleNamespace(checkpoint="legacy.pt"), {}, {}, {})
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            cv.build_parser().parse_args(["--data_dir", "data", "--output_dir", "run",
                                          "--init_checkpoint", "legacy.pt"])

    def test_runtime_sources_parse_without_importing_gpu_dependencies(self):
        for name in cv.CODE_FILES:
            ast.parse((ROOT / name).read_text(encoding="utf-8-sig"), filename=name)

    def test_ablation_preserves_splits_and_all_other_model_settings(self):
        with tempfile.TemporaryDirectory() as directory:
            args, groups, _, sources, _, full, _ = self.fixture(Path(directory))
            args.node_interaction = "none"
            args.output_dir = Path(directory) / "no_interaction"
            _, ablation = cv.prepare_run(args, groups, sources)
            self.assertEqual(full["folds"], ablation["folds"])
            self.assertEqual(full["sources"], ablation["sources"])
            configs = [dict(record["model_config"]) for record in (full, ablation)]
            self.assertEqual(["full", "none"], [c.pop("NODE_INTERACTION") for c in configs])
            self.assertEqual(configs[0], configs[1])
            self.assertNotEqual(full["run_id"], ablation["run_id"])
            args.resume = True
            args.node_interaction = "full"
            with self.assertRaisesRegex(ValueError, "Resume refused"):
                cv.prepare_run(args, groups, sources)
            args.node_interaction = "none"
            args.input_mode = "full_graph"
            with self.assertRaisesRegex(ValueError, "requires input_mode"):
                cv.model_config(args)

    def test_checkpoint_architecture_metadata_defaults_and_conflicts(self):
        resolve = cv.evaluation.resolve_node_interaction
        for checkpoint in (None, {}, {"model_state_dict": {}}):
            self.assertEqual("full", resolve(checkpoint))
        self.assertEqual("none", resolve({"config": {"node_interaction": "none"}}))
        self.assertEqual("none", resolve({"node_interaction": "none",
                                         "config": {"node_interaction": "none"}}))
        for checkpoint in (
            {"node_interaction": "invalid"},
            {"node_interaction": "none", "config": {"node_interaction": "full"}},
            {"node_interaction": ["none"]},
        ):
            with self.assertRaisesRegex(ValueError, "Invalid or conflicting"):
                resolve(checkpoint)

    def test_flat_mode_keeps_fold_roles_and_requires_matching_layout(self):
        with tempfile.TemporaryDirectory() as directory:
            args, groups, _, sources, _, old, _ = self.fixture(Path(directory))
            args.case_representation = "flat_concat"
            with self.assertRaisesRegex(ValueError, "requires raw_text"):
                cv.model_config(args)
            args.node_interaction = "none"
            args.output_dir = Path(directory) / "flat"
            _, flat = cv.prepare_run(args, groups, sources)
            self.assertEqual(old["folds"], flat["folds"])
            self.assertEqual(old["sources"], flat["sources"])
            self.assertEqual(128, flat["flat_input_policy"]["source_truncation_per_node"])
            self.assertEqual("flat_concat", flat["case_representation"])
            args.resume = True
            args.flat_max_seq_len = 512
            with self.assertRaisesRegex(ValueError, "Resume refused"):
                cv.prepare_run(args, groups, sources)
            for budget in (127, 513):
                args.flat_max_seq_len = budget
                with self.assertRaisesRegex(ValueError, "between MAX_SEQ_LEN"):
                    cv.model_config(args)

    def test_case_layout_metadata_has_safe_legacy_defaults(self):
        e = cv.evaluation
        self.assertEqual("nodes", e.resolve_case_representation({}))
        self.assertEqual(256, e.resolve_flat_max_seq_len({}))
        self.assertEqual("flat_concat", e.resolve_case_representation(
            {"config": {"case_representation": "flat_concat"}}))
        self.assertEqual(512, e.resolve_flat_max_seq_len({"flat_max_seq_len": 512}))
        for record in (
            {"case_representation": "invalid"},
            {"case_representation": "nodes", "config": {"case_representation": "flat_concat"}},
        ):
            with self.assertRaises(ValueError):
                e.resolve_case_representation(record)
        for record in ({"flat_max_seq_len": True}, {"flat_max_seq_len": 513},
                       {"flat_max_seq_len": 256, "config": {"flat_max_seq_len": 512}}):
            with self.assertRaises(ValueError):
                e.resolve_flat_max_seq_len(record)

    def test_facts_flat_control_changes_only_input_and_preserves_four_roles(self):
        with tempfile.TemporaryDirectory() as directory:
            args, groups, original, sources, _, _, lexical = self.fixture(Path(directory))
            args.node_interaction = "none"
            args.case_representation = "flat_concat"
            args.output_dir = Path(directory) / "charged"
            _, charged = cv.prepare_run(args, groups, sources)
            args.input_mode = "raw_text"
            args.output_dir = Path(directory) / "facts"
            output, facts = cv.prepare_run(args, groups, sources)
            self.assertEqual(charged["folds"], facts["folds"])
            self.assertEqual(charged["sources"], facts["sources"])
            first, second = copy.deepcopy(charged["model_config"]), copy.deepcopy(facts["model_config"])
            self.assertEqual("raw_text+charges", first.pop("INPUT_MODE"))
            self.assertEqual("raw_text", second.pop("INPUT_MODE"))
            self.assertEqual(first, second)
            FakeBackend.events = []
            results = [
                cv.run_fold(args, output, facts, fold, groups, original, lexical, FakeBackend)
                for fold in facts["folds"]
            ]
            summary = cv.aggregate_results(facts, results)
            self.assertTrue(summary["complete"])
            self.assertEqual("raw_text", summary["input_mode"])
            args.resume = True
            args.input_mode = "raw_text+charges"
            with self.assertRaisesRegex(ValueError, "Resume refused"):
                cv.prepare_run(args, groups, sources)

    def test_flat_checkpoint_cannot_switch_input_information(self):
        config = cv.model_config(cv.build_parser().parse_args([
            "--data_dir", "data", "--output_dir", "out", "--node_interaction", "none",
            "--case_representation", "flat_concat", "--input_mode", "raw_text",
        ]))
        checkpoint = {"case_representation": "flat_concat", "flat_max_seq_len": 256,
                      "input_mode": "raw_text"}
        cv.evaluation.validate_case_layout(checkpoint, config)
        for record in (
            dict(checkpoint, input_mode="raw_text+charges"),
            dict(checkpoint, config={"input_mode": "raw_text+charges"}),
            dict(checkpoint, input_mode="full_graph"),
        ):
            with self.assertRaisesRegex(ValueError, "flat input mode"):
                cv.evaluation.validate_case_layout(record, config)


if __name__ == "__main__":
    unittest.main()
