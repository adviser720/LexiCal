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
import run_sailer_lecardv2 as runner


class SailerV2Tests(unittest.TestCase):
    def fixture(self, root):
        data = root / "data"
        data.mkdir()
        groups = {}
        rows = []
        for i in range(800):
            q = f"q_{i}"
            groups[q] = [("d_1", 1, 3.), ("d_2", 0, 0.)]
            rows.append({"case_id": q, "raw_text": f"facts {i}", "charges": ["ignored label"],
                         "reason": "not SAILER input"})
        rows += [{"case_id": cid, "raw_text": cid, "charges": []} for cid in ("d_1", "d_2")]
        cases = data / "cases.jsonl"
        cases.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
        original_ids = {"train": [f"q_{i}" for i in range(576)],
                        "val": [f"q_{i}" for i in range(576, 640)],
                        "test": [f"q_{i}" for i in range(640, 800)]}
        for split, ids in original_ids.items():
            pairs = [{"case_id_a": q, "case_id_b": cid, "label": label, "relevance": rel}
                     for q in ids for cid, label, rel in groups[q]]
            (data / f"{split}_pairs.jsonl").write_text(
                "".join(json.dumps(row) + "\n" for row in pairs), encoding="utf-8")
        score_cache = root / "original_score_cache.json"
        runner.save(score_cache, {"not_used_for_inference": True})
        roles = {"train": original_ids["train"], "early_stop": original_ids["val"][:32],
                 "calibration": original_ids["val"][32:], "test": original_ids["test"]}
        source_paths = {"cases.jsonl": cases, "score_cache": score_cache,
                        **{f"{s}_pairs.jsonl": data / f"{s}_pairs.jsonl" for s in original_ids}}
        source_hashes = runner.hashes(source_paths)
        split_content = {
            "protocol": runner.REFERENCE_PROTOCOL, "split_seed": 42,
            "source_sha256": {name: digest for name, digest in source_hashes.items() if name != "cases.jsonl"},
            "original_pair_counts": {s: 2 * len(ids) for s, ids in original_ids.items()},
            "fold": {"fold_index": 1, "roles": roles},
        }
        split = {"reference_id": runner.cv.object_hash(split_content), **split_content}
        reference_content = {
            "protocol": runner.REFERENCE_PROTOCOL, "reference_id": split["reference_id"],
            "fold": split["fold"], "tie_policy": runner.evaluation.SCORE_TIE_POLICY,
            "sources": {name: {"path": str(path), "sha256": source_hashes[name]}
                        for name, path in source_paths.items()},
            "code_sha256": {name: runner.sha256(ROOT / name) for name in runner.COPIED_REFERENCE_CODE},
        }
        ref = {"run_id": runner.cv.object_hash(reference_content), **reference_content}
        manifest_path, split_path = root / "reference_manifest.json", root / "reference_split.json"
        runner.save(manifest_path, ref)
        runner.save(split_path, split)
        pins = {"reference_manifest": runner.sha256(manifest_path),
                "reference_split": runner.sha256(split_path)}
        args = runner.build_parser().parse_args([
            "--data_dir", str(data), "--score_cache", str(score_cache),
            "--reference_manifest", str(manifest_path), "--reference_split", str(split_path),
            "--model_dir", str(root / "model"), "--output_dir", str(root / "output"), "--device", "cpu"])
        return args, pins, groups

    def argv(self, args):
        return [piece for name in ("data_dir", "score_cache", "reference_manifest", "reference_split",
                                    "model_dir", "output_dir", "device")
                for piece in (f"--{name}", str(getattr(args, name)))]

    def fake_infer(self, args, texts, sample_only):
        import numpy as np
        ids = list(texts)
        vectors = np.array([[0., 1.] if cid == "d_2" else [1., 0.] for cid in ids], dtype=np.float32)
        return ids, vectors, {"training_performed": False, "full_evaluation_performed": not sample_only}

    def mocks(self, pins):
        return (mock.patch.object(runner, "REFERENCE_HASHES", pins),
                mock.patch.object(runner.checkpoint, "verify_official_files", return_value={}))

    def test_exact_roles_raw_text_and_no_train_query_encoding(self):
        with tempfile.TemporaryDirectory() as directory:
            args, pins, _ = self.fixture(Path(directory))
            with mock.patch.object(runner, "REFERENCE_HASHES", pins):
                groups, ref, sources = runner.load_inputs(args)
                output, manifest, texts, data = runner.prepare_run(args, groups, ref, sources)
            self.assertEqual({"train": 576, "early_stop": 32, "calibration": 32, "test": 160},
                             manifest["role_query_counts"])
            self.assertEqual("facts 640", texts["test"]["q_640"])
            self.assertNotIn("q_0", texts["test"])
            self.assertNotIn("q_576", texts["calibration"])
            self.assertFalse(data["model_loaded"])
            self.assertFalse(manifest["original_score_cache_used_for_inference"])
            self.assertEqual(ref["fold"], runner.read(output / "query_roles.json")["fold"])

    def test_separate_cases_path_allowed_and_same_identity_enforced(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            args, pins, _ = self.fixture(root)
            copied = root / "metadata" / "cases.jsonl"
            copied.parent.mkdir()
            copied.write_bytes((args.data_dir / "cases.jsonl").read_bytes())
            args.cases = copied
            with mock.patch.object(runner, "REFERENCE_HASHES", pins):
                _, _, sources = runner.load_inputs(args)
            self.assertEqual(str(copied), sources["cases.jsonl"]["path"])
            copied.write_bytes(b"changed")
            with mock.patch.object(runner, "REFERENCE_HASHES", pins), \
                 self.assertRaisesRegex(ValueError, "source bytes"):
                runner.load_inputs(args)

    def test_unpinned_references_and_protocol_role_changes_rejected(self):
        for kind in ("pin", "protocol", "overlap", "candidates"):
            with self.subTest(kind=kind), tempfile.TemporaryDirectory() as directory:
                args, pins, _ = self.fixture(Path(directory))
                if kind == "pin":
                    pins["reference_split"] = "0" * 64
                else:
                    ref = runner.read(args.reference_manifest)
                    split = runner.read(args.reference_split)
                    if kind == "protocol":
                        ref["protocol"] = split["protocol"] = "independent_outer_folds_v1"
                    elif kind == "overlap":
                        ref["fold"]["roles"]["calibration"][0] = ref["fold"]["roles"]["test"][0]
                        split["fold"] = ref["fold"]
                    else:
                        path = args.data_dir / "test_pairs.jsonl"
                        path.write_text(path.read_text(encoding="utf-8").replace('"d_1"', '"d_3"', 1),
                                        encoding="utf-8")
                    split["reference_id"] = runner.cv.object_hash(
                        {k: v for k, v in split.items() if k != "reference_id"})
                    ref["reference_id"] = split["reference_id"]
                    ref["run_id"] = runner.cv.object_hash({k: v for k, v in ref.items() if k != "run_id"})
                    runner.save(args.reference_split, split)
                    runner.save(args.reference_manifest, ref)
                    pins = {"reference_manifest": runner.sha256(args.reference_manifest),
                            "reference_split": runner.sha256(args.reference_split)}
                with mock.patch.object(runner, "REFERENCE_HASHES", pins), self.assertRaises(ValueError):
                    runner.load_inputs(args)

    def test_dry_run_has_no_framework_import_download_or_ranking(self):
        with tempfile.TemporaryDirectory() as directory:
            args, _, _ = self.fixture(Path(directory))
            code = (
                "import sys; import run_sailer_lecardv2 as r; "
                "a=r.build_parser().parse_args(sys.argv[1:]); "
                "r.REFERENCE_HASHES={'reference_manifest':r.sha256(a.reference_manifest),"
                "'reference_split':r.sha256(a.reference_split)}; "
                "r.main(sys.argv[1:]); assert 'torch' not in sys.modules; "
                "assert 'transformers' not in sys.modules"
            )
            result = subprocess.run([sys.executable, "-X", "utf8", "-B", "-c", code,
                                     *self.argv(args), "--dry_run"], cwd=ROOT,
                                    capture_output=True, text=True, encoding="utf-8", timeout=30)
            self.assertEqual(0, result.returncode, result.stdout + result.stderr)
            self.assertFalse(args.model_dir.exists())
            self.assertFalse((args.output_dir / "result.json").exists())
            self.assertFalse((args.output_dir / "fold_1").exists())
            self.assertTrue((args.output_dir / "data_preflight.json").exists())

    def test_dry_run_verifies_files_without_forward_or_ranking(self):
        with tempfile.TemporaryDirectory() as directory:
            args, pins, _ = self.fixture(Path(directory))
            p1, p2 = self.mocks(pins)
            with p1, p2, mock.patch.object(runner, "infer", side_effect=AssertionError("Forward")), \
                 mock.patch.object(runner.checkpoint, "download_official_files",
                                   side_effect=AssertionError("Download")):
                runner.main(self.argv(args) + ["--dry_run", "--verify_model_files"])
            self.assertTrue((args.output_dir / "model_record.json").exists())
            self.assertTrue((args.output_dir / "protocol_frozen.json").exists())
            self.assertFalse((args.output_dir / "model_preflight.json").exists())
            self.assertFalse((args.output_dir / "complete.json").exists())

    def test_smoke_no_ranking_and_no_overwrite_or_post_evaluation_smoke(self):
        with tempfile.TemporaryDirectory() as directory:
            args, pins, _ = self.fixture(Path(directory))
            p1, p2 = self.mocks(pins)
            with p1, p2, mock.patch.object(runner, "infer", side_effect=self.fake_infer) as infer, \
                 mock.patch.object(runner, "run_role", side_effect=AssertionError("Ranking")):
                runner.main(self.argv(args) + ["--check_model"])
                self.assertTrue(infer.call_args.kwargs["sample_only"])
                self.assertFalse((args.output_dir / "result.json").exists())
                with self.assertRaisesRegex(ValueError, "Smoke record already"):
                    runner.main(self.argv(args) + ["--resume", "--check_model"])

    def test_completed_resume_uses_cache_and_one_model_not_seed_sd(self):
        with tempfile.TemporaryDirectory() as directory:
            args, pins, _ = self.fixture(Path(directory))
            p1, p2 = self.mocks(pins)
            with p1, p2, mock.patch.object(runner, "infer", side_effect=self.fake_infer) as infer:
                runner.main(self.argv(args))
                self.assertEqual(2, infer.call_count)
                runner.main(self.argv(args) + ["--resume"])
                self.assertEqual(2, infer.call_count)
                with self.assertRaisesRegex(ValueError, "already evaluated"):
                    runner.main(self.argv(args) + ["--resume", "--check_model"])
            result = runner.read(args.output_dir / "result.json")
            self.assertEqual(160, len(result["test_query_ids"]))
            self.assertEqual(32, len(result["calibration_query_ids"]))
            self.assertEqual(0, result["independent_training_runs"])
            self.assertEqual(1., result["methods"][runner.METHOD]["test_metrics"]["map"])
            self.assertNotIn("sample_sd", result)
            self.assertFalse(result["test_used_for_selection"])

    def test_interrupted_test_reuses_complete_calibration_only(self):
        with tempfile.TemporaryDirectory() as directory:
            args, pins, _ = self.fixture(Path(directory))
            p1, p2 = self.mocks(pins)
            call_count = 0
            def interrupted(*args, **kwargs):
                nonlocal call_count
                call_count += 1
                if call_count == 2:
                    raise RuntimeError("Interrupted test")
                return self.fake_infer(*args, **kwargs)
            with p1, p2:
                with mock.patch.object(runner, "infer", side_effect=interrupted), \
                     self.assertRaisesRegex(RuntimeError, "Interrupted"):
                    runner.main(self.argv(args))
                calibration_hash = runner.sha256(args.output_dir / "fold_1/calibration_scores.json")
                with mock.patch.object(runner, "infer", side_effect=self.fake_infer) as infer:
                    runner.main(self.argv(args) + ["--resume"])
                    self.assertEqual(1, infer.call_count)
                    self.assertNotIn("q_608", infer.call_args.args[1])
                self.assertEqual(calibration_hash, runner.sha256(args.output_dir / "fold_1/calibration_scores.json"))

    def test_score_marker_and_complete_artifact_tampering_rejected(self):
        for kind in ("score", "marker", "qrels_and_marker", "frozen", "model_record"):
            with self.subTest(kind=kind), tempfile.TemporaryDirectory() as directory:
                args, pins, _ = self.fixture(Path(directory))
                p1, p2 = self.mocks(pins)
                with p1, p2, mock.patch.object(runner, "infer", side_effect=self.fake_infer) as infer:
                    runner.main(self.argv(args))
                    path = args.output_dir / "fold_1/test_scores.json"
                    if kind == "score":
                        record = runner.read(path)
                        record["scores"][runner.METHOD]["q_640"]["d_1"] = -.5
                        runner.save(path, record)
                    elif kind == "marker":
                        runner.save(args.output_dir / "fold_1/test_scoring_complete.json", {})
                    elif kind == "qrels_and_marker":
                        record = runner.read(path)
                        record["qrels"]["q_640"][0]["relevance"] = 0
                        runner.save(path, record)
                        marker = runner.read(args.output_dir / "fold_1/test_scoring_complete.json")
                        marker["score_sha256"] = runner.sha256(path)
                        runner.save(args.output_dir / "fold_1/test_scoring_complete.json", marker)
                    elif kind == "frozen":
                        runner.save(args.output_dir / "protocol_frozen.json", {})
                    else:
                        runner.save(args.output_dir / "model_record.json", {})
                    with self.assertRaises(ValueError):
                        runner.main(self.argv(args) + ["--resume"])
                    self.assertEqual(2, infer.call_count)

    def test_changed_batch_inputs_or_missing_manifest_cannot_resume(self):
        with tempfile.TemporaryDirectory() as directory:
            args, pins, _ = self.fixture(Path(directory))
            with mock.patch.object(runner, "REFERENCE_HASHES", pins):
                with self.assertRaisesRegex(ValueError, "Cannot resume"):
                    runner.main(self.argv(args) + ["--dry_run", "--resume"])
                runner.main(self.argv(args) + ["--dry_run"])
                with self.assertRaisesRegex(ValueError, "Resume refused"):
                    runner.main(self.argv(args) + ["--dry_run", "--resume", "--batch_size", "8"])
                path = args.data_dir / "test_pairs.jsonl"
                path.write_text(path.read_text(encoding="utf-8").replace('"relevance": 3.0', '"relevance": 2.0', 1),
                                encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "source bytes"):
                    runner.main(self.argv(args) + ["--dry_run", "--resume"])

    def test_numpy_cosines_finite_dtype_coverage_and_tie_metrics(self):
        import numpy as np
        groups = {"q": [("d_10", 0, 0.), ("d_2", 1, 3.)]}
        ids = ["q", "d_2", "d_10"]
        vectors = np.array([[1., 0.], [0., 1.], [0., 1.]], dtype=np.float32)
        scores = runner.score_embeddings(ids, vectors, groups)
        self.assertEqual({"q": {"d_10": 0., "d_2": 0.}}, scores)
        metrics, _ = runner.calibration.measure(scores, groups)
        self.assertEqual(1., metrics["map"])
        self.assertEqual(1., metrics["ndcg@10"])
        for invalid in (vectors.astype(np.float64), vectors * 2, vectors * float("nan")):
            with self.assertRaises(ValueError):
                runner.score_embeddings(ids, invalid, groups)
        with self.assertRaisesRegex(ValueError, "Missing encoded"):
            runner.score_embeddings(ids[:2], vectors[:2], groups)

    def test_invalid_paths_and_fixed_cli_options(self):
        with tempfile.TemporaryDirectory() as directory:
            args, _, _ = self.fixture(Path(directory))
            args.output_dir = args.data_dir / "output"
            with self.assertRaisesRegex(ValueError, "separate"):
                runner.validate_paths(args)
            args.output_dir = Path(directory) / "output"
            args.dry_run, args.download_model = True, True
            with self.assertRaisesRegex(ValueError, "cannot download"):
                runner.validate_paths(args)
            with self.assertRaises(SystemExit):
                runner.build_parser().parse_args(self.argv(args) + ["--max_length", "256"])
            with self.assertRaises(SystemExit):
                runner.build_parser().parse_args(self.argv(args) + ["--seed", "43"])

    def test_model_sha_and_loading_info_policy(self):
        checkpoint = runner.checkpoint
        self.assertEqual("CSHaitao/SAILER_zh", checkpoint.MODEL_ID)
        self.assertEqual("7b6bd0c2f3eca94c7bf89c79469ec523080dc040", checkpoint.REVISION)
        self.assertTrue(checkpoint.audit_loading_info({
            "missing_keys": ["pooler.dense.weight"], "unexpected_keys": ["c_head.a", "cls.a"]})[
                "encoder_weights_complete"])
        with self.assertRaisesRegex(ValueError, "not loaded"):
            checkpoint.audit_loading_info({"missing_keys": ["bert.encoder.layer.0.weight"]})
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data = b"{}"
            (root / "config.json").write_bytes(data)
            digest = hashlib.sha1(f"blob {len(data)}\0".encode("ascii") + data).hexdigest()
            specs = {"config.json": (2, "git_sha1", digest)}
            checkpoint.verify_official_files(root, specs)
            (root / "tokenizer.json").write_bytes(b"override")
            with self.assertRaisesRegex(ValueError, "override"):
                checkpoint.verify_official_files(root, specs)


PREFLIGHT = ROOT.parent / "tmp" / "lecardv2_sailer_data_preflight_20261118"


@unittest.skipUnless((PREFLIGHT / "data_preflight.json").exists(), "Requires local real-data preflight")
class SavedPreflightTests(unittest.TestCase):
    def test_real_data_model_and_frozen_records_are_not_inference_results(self):
        manifest = runner.read(PREFLIGHT / "manifest.json")
        data = runner.read(PREFLIGHT / "data_preflight.json")
        model = runner.read(PREFLIGHT / "model_record.json")
        runner.verify_inputs(manifest, model)
        frozen = runner.read(PREFLIGHT / "protocol_frozen.json")
        for name, digest in frozen["artifact_sha256"].items():
            self.assertEqual(digest, runner.sha256(PREFLIGHT / name))
        self.assertEqual({"train": 576, "early_stop": 32, "calibration": 32, "test": 160},
                         manifest["role_query_counts"])
        self.assertEqual({"train": 57459, "early_stop": 3199, "calibration": 3197, "test": 15985},
                         manifest["role_pair_counts"])
        self.assertEqual(55992, data["original_case_count"])
        self.assertEqual(16358, data["scoring_unique_case_count"])
        self.assertEqual({"calibration": 3057, "test": 13916}, data["role_unique_case_counts"])
        self.assertFalse(data["model_loaded"])
        self.assertFalse(data["gpu_checked"])
        self.assertFalse((PREFLIGHT / "fold_1").exists())
        self.assertFalse((PREFLIGHT / "result.json").exists())
        self.assertFalse((PREFLIGHT / "model_preflight.json").exists())
        self.assertEqual("61c14dcaf1aec091870441cd4c77f05726cec3ad0f79bee317f72ddf240a9471",
                         model["files"]["pytorch_model.bin"]["sha256"])


if __name__ == "__main__":
    unittest.main()
