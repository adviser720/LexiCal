"""SAILER provenance, fixed-pool ranking and zero-shot inference contracts."""

import hashlib
import io
import statistics
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import eval_sailer_locked_cv as runner
import sailer_checkpoint as checkpoint
import test_cross_encoder_nested_cv as fixtures


def specification(content, kind="sha256"):
    payload = f"blob {len(content)}\0".encode("ascii") + content
    digest = (hashlib.sha1(payload).hexdigest() if kind == "git_sha1"
              else hashlib.sha256(content).hexdigest())
    return len(content), kind, digest


class CheckpointTests(unittest.TestCase):
    def test_sha256_git_blob_hashes_and_local_overrides(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            files = {"config.json": b"{}", "pytorch_model.bin": b"test weights"}
            specs = {name: specification(data, "git_sha1" if name.endswith("json") else "sha256")
                     for name, data in files.items()}
            for name, data in files.items():
                (root / name).write_bytes(data)
            actual = checkpoint.verify_official_files(root, specs)
            self.assertEqual(set(files), set(actual))
            (root / "tokenizer.json").write_bytes(b"override")
            with self.assertRaisesRegex(ValueError, "override"):
                checkpoint.verify_official_files(root, specs)
            (root / "tokenizer.json").unlink()
            (root / "config.json").write_bytes(b"[]")
            with self.assertRaisesRegex(ValueError, "hash mismatch"):
                checkpoint.verify_official_files(root, specs)

    def test_downloader_pin_validation_cleanup_and_refusal_to_overwrite(self):
        class Response(io.BytesIO):
            def geturl(self):
                return "https://official-cdn.example/test"

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            specs = {"config.json": specification(b"{}")}
            with mock.patch.object(checkpoint.urllib.request, "urlopen",
                                   return_value=Response(b"{}")) as request:
                checkpoint.download_official_files(root, checkpoint.ENDPOINTS[0], specs)
                self.assertIn(checkpoint.REVISION, request.call_args.args[0].full_url)
            with mock.patch.object(checkpoint.urllib.request, "urlopen") as request:
                checkpoint.download_official_files(root, checkpoint.ENDPOINTS[0], specs)
                request.assert_not_called()
                (root / "config.json").write_bytes(b"[]")
                with self.assertRaisesRegex(ValueError, "hash mismatch"):
                    checkpoint.download_official_files(root, checkpoint.ENDPOINTS[0], specs)
                request.assert_not_called()
            (root / "config.json").unlink()
            with mock.patch.object(checkpoint.urllib.request, "urlopen",
                                   return_value=Response(b"wrong size")):
                with self.assertRaisesRegex(ValueError, "exceeds"):
                    checkpoint.download_official_files(root, checkpoint.ENDPOINTS[0], specs)
                self.assertEqual([], list(root.iterdir()))
            with self.assertRaisesRegex(ValueError, "Unapproved"):
                checkpoint.download_official_files(root, "http://untrusted.example", specs)

    def test_loading_info_rejects_missing_encoder_or_unrecognized_weights(self):
        valid = {
            "missing_keys": ["pooler.dense.bias", "pooler.dense.weight"],
            "unexpected_keys": ["cls.predictions.decoder.weight",
                                "c_head.0.attention.self.key.weight",
                                "cause_head.0.attention.self.key.weight"], "mismatched_keys": [],
            "error_msgs": [],
        }
        self.assertTrue(checkpoint.audit_loading_info(valid)["encoder_weights_complete"])
        for key, value in (
                ("missing_keys", ["bert.encoder.layer.0.attention.self.query.weight"]),
                ("unexpected_keys", ["unknown_encoder.weight"]),
                ("mismatched_keys", [("embeddings.word_embeddings.weight", (2, 2), (3, 3))]),
                ("error_msgs", ["bad state"])):
            with self.subTest(key=key):
                info = {**valid, key: value}
                with self.assertRaises(ValueError):
                    checkpoint.audit_loading_info(info)

    def test_final_cls_pooling_and_normalization_with_tiny_bert(self):
        import torch
        import numpy as np
        from transformers import BertConfig, BertModel, BertTokenizerFast

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "vocab.txt"
            path.write_text("[PAD]\n[UNK]\n[CLS]\n[SEP]\n[MASK]\nhello\ncase\n",
                            encoding="utf-8")
            tokenizer = BertTokenizerFast(vocab_file=str(path))
            torch.manual_seed(7)
            model = BertModel(BertConfig(
                vocab_size=7, hidden_size=12, num_hidden_layers=1,
                num_attention_heads=3, intermediate_size=16, max_position_embeddings=16,
            )).eval().requires_grad_(False)
            texts = ["hello case", "case"]
            vectors, lengths = checkpoint.encode_texts(
                model, tokenizer, torch.device("cpu"), texts, 2, 16)
            batch = tokenizer(texts, padding=True, return_tensors="pt")
            with torch.inference_mode():
                hidden = model(**batch).last_hidden_state
                expected = torch.nn.functional.normalize(hidden[:, 0], dim=1).numpy()
                masked = hidden * batch["attention_mask"].unsqueeze(-1)
                mean = masked.sum(1) / batch["attention_mask"].sum(1).unsqueeze(-1)
                mean = torch.nn.functional.normalize(mean, dim=1).numpy()
            np.testing.assert_allclose(expected, vectors, atol=1e-6)
            np.testing.assert_allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=1e-6)
            self.assertFalse(np.allclose(mean, vectors))
            self.assertEqual([4, 3], lengths)
            model.train()
            with self.assertRaisesRegex(ValueError, "evaluation mode"):
                checkpoint.encode_texts(model, tokenizer, torch.device("cpu"), texts, 2, 16)


class SailerCVTests(unittest.TestCase):
    def fixture(self, root):
        old_args, groups, rows, sources = fixtures.CrossEncoderCVTests().fixture(root)
        args = runner.build_parser().parse_args([
            "--data_dir", str(old_args.data_dir), "--fold_manifest", str(old_args.fold_manifest),
            "--reference_summary", str(old_args.reference_summary),
            "--model_dir", str(root / "sailer_model"), "--output_dir", str(root / "sailer_run"),
            "--device", "cpu",
        ])
        return args, groups, rows, sources

    def argv(self, args):
        return [part for key in ("data_dir", "fold_manifest", "reference_summary",
                                "model_dir", "output_dir", "device")
                for part in (f"--{key}", str(getattr(args, key)))]

    def test_locked_roles_effective_hashes_and_text_only(self):
        with tempfile.TemporaryDirectory() as directory:
            args, groups, rows, sources = self.fixture(Path(directory))
            with mock.patch.object(runner.cv, "make_folds", side_effect=AssertionError("Resplitting")):
                output, manifest, texts, preflight = runner.prepare_run(args, groups, rows, sources)
            self.assertEqual(runner.read_json(args.fold_manifest)["folds"], manifest["folds"])
            self.assertEqual(17, len(texts))
            self.assertEqual("query 0", texts["query_0"])
            self.assertFalse(preflight["model_loaded"])
            for fold in manifest["folds"]:
                path = output / f"fold_{fold['fold_index']}" / "split_manifest.json"
                self.assertEqual(manifest["reference_split_sha256"][str(fold["fold_index"])],
                                 runner.sha256(path))

    def test_resume_rejects_changed_settings_inputs_or_fold_data(self):
        for change in ("settings", "input", "fold"):
            with self.subTest(change=change), tempfile.TemporaryDirectory() as directory:
                args, groups, rows, sources = self.fixture(Path(directory))
                output, manifest, _, _ = runner.prepare_run(args, groups, rows, sources)
                args.resume = True
                self.assertEqual(manifest, runner.prepare_run(args, groups, rows, sources)[1])
                if change == "settings":
                    args.batch_size += 1
                elif change == "input":
                    path = args.data_dir / "cases.jsonl"
                    path.write_text(path.read_text(encoding="utf-8").replace("query 0", "changed"),
                                    encoding="utf-8")
                    groups, rows, sources = runner.cv.load_inputs(args.data_dir)
                else:
                    (output / "fold_1" / "test_pairs.jsonl").write_bytes(b"changed")
                with self.assertRaises(ValueError):
                    runner.prepare_run(args, groups, rows, sources)

    def test_missing_raw_text_and_nested_paths_are_rejected(self):
        groups = {"q": [("d", 1, 3.0)]}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "invalid_cases.jsonl"
            path.write_text('{"case_id": "q", "raw_text": ""}\n', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "raw_text"):
                runner.raw_texts(path, groups)
            args, _, _, _ = self.fixture(root)
            args.output_dir = args.data_dir / "output"
            with self.assertRaisesRegex(ValueError, "non-nested"):
                runner.validate_paths(args)

    def test_dry_run_no_torch_no_download_no_model(self):
        with tempfile.TemporaryDirectory() as directory:
            args, _, _, _ = self.fixture(Path(directory))
            argv = self.argv(args) + ["--dry_run"]
            code = ("import sys; import eval_sailer_locked_cv as r; "
                    "r.main(sys.argv[1:]); "
                    "assert 'torch' not in sys.modules; assert 'transformers' not in sys.modules")
            result = subprocess.run(
                [sys.executable, "-B", "-X", "utf8", "-c", code, *argv],
                cwd=ROOT, capture_output=True, text=True, encoding="utf-8", timeout=45)
            self.assertEqual(0, result.returncode, result.stdout + result.stderr)
            self.assertFalse(args.model_dir.exists())
            self.assertFalse((args.output_dir / "summary.json").exists())
            with self.assertRaisesRegex(ValueError, "cannot download"):
                runner.main(argv + ["--download_model"])

    def test_candidate_cosines_grades_ties_and_sample_sd(self):
        import numpy as np

        groups = {"q": [("d2", 0, 0.0), ("d1", 1, 3.0)]}
        vectors = np.array([[1, 0], [0, 1], [0, 1]], dtype=np.float32)
        scores = runner.score_embeddings(["q", "d1", "d2"], vectors, groups)
        self.assertEqual({"q": {"d2": 0.0, "d1": 0.0}}, scores)
        metrics, _ = runner.cv.calibration.measure(scores, groups)
        self.assertEqual(1.0, metrics["map"])
        with self.assertRaisesRegex(ValueError, "L2"):
            runner.score_embeddings(["q", "d1", "d2"], vectors * 2, groups)
        with tempfile.TemporaryDirectory() as directory:
            args, groups, rows, sources = self.fixture(Path(directory))
            output, manifest, _, _ = runner.prepare_run(args, groups, rows, sources)
            scores = {q: {cid: float(cid == "1") for cid, _, _ in items}
                      for q, items in groups.items()}
            for q in manifest["folds"][0]["roles"]["test"]:
                scores[q] = {cid: -score for cid, score in scores[q].items()}
            cache = runner.score_record(scores, groups, {}, {})
            runner.save_json(output / "score_cache.json", cache)
            summary = runner.evaluate(output, manifest, groups, cache, {"files_sha256": "test"})
            metric = summary["summary"][runner.METHOD]["map"]
            self.assertAlmostEqual(statistics.mean([0.5, 1, 1]), metric["fold_mean"])
            self.assertAlmostEqual(statistics.stdev([0.5, 1, 1]), metric["fold_std"])
            self.assertEqual(set(groups), set(summary["out_of_fold_per_query_metrics"][runner.METHOD]))
            self.assertEqual(0, summary["independent_training_runs"])
            self.assertEqual(groups["query_0"][0][2], cache["qrels"]["query_0"][0]["relevance"])

    def test_main_resume_uses_cache_but_refuses_tampering(self):
        import numpy as np

        for corrupt in (False, True):
            with self.subTest(corrupt=corrupt), tempfile.TemporaryDirectory() as directory:
                args, _, _, _ = self.fixture(Path(directory))
                def infer(unused_args, texts, sample_only):
                    self.assertFalse(sample_only)
                    ids = list(texts)
                    vectors = np.array([[0, 1] if cid == "2" else [1, 0]
                                        for cid in ids], dtype=np.float32)
                    return ids, vectors, {"training_performed": False}
                with mock.patch.object(runner.checkpoint, "verify_official_files", return_value={}), \
                     mock.patch.object(runner, "infer", side_effect=infer) as model:
                    runner.main(self.argv(args))
                    self.assertEqual(1, model.call_count)
                    if corrupt:
                        path = args.output_dir / "score_cache.json"
                        cache = runner.read_json(path)
                        cache["qrels"]["query_0"][0]["relevance"] = 0
                        runner.save_json(path, cache)
                        with self.assertRaisesRegex(ValueError, "Score cache changed"):
                            runner.main(self.argv(args) + ["--resume"])
                    else:
                        runner.main(self.argv(args) + ["--resume"])
                    self.assertEqual(1, model.call_count)

    def test_check_model_never_emits_ranking_metrics(self):
        with tempfile.TemporaryDirectory() as directory:
            args, _, _, _ = self.fixture(Path(directory))
            with mock.patch.object(runner.checkpoint, "verify_official_files", return_value={}), \
                 mock.patch.object(runner, "infer", return_value=([], [], {"training_performed": False})) as model, \
                 mock.patch.object(runner, "evaluate", side_effect=AssertionError("No evaluation")):
                runner.main(self.argv(args) + ["--check_model"])
                self.assertTrue(model.call_args.kwargs["sample_only"])
                self.assertTrue((args.output_dir / "model_preflight.json").exists())
                self.assertFalse((args.output_dir / "score_cache.json").exists())
                self.assertFalse((args.output_dir / "summary.json").exists())

    def test_new_model_identity_cannot_reuse_an_existing_run(self):
        with tempfile.TemporaryDirectory() as directory:
            args, groups, rows, sources = self.fixture(Path(directory))
            output, manifest, _, _ = runner.prepare_run(args, groups, rows, sources)
            with mock.patch.object(runner.checkpoint, "verify_official_files", return_value={"a": "old"}):
                runner.model_record(args, output, manifest)
            with mock.patch.object(runner.checkpoint, "verify_official_files", return_value={"a": "new"}):
                with self.assertRaisesRegex(ValueError, "model record changed"):
                    runner.model_record(args, output, manifest)


if __name__ == "__main__":
    unittest.main()
