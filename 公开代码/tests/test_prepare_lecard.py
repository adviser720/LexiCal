import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import prepare_lecard as preparation


class PrepareLeCaRDTests(unittest.TestCase):
    def write_json(self, path, value):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value), encoding="utf-8")
        return str(path)

    def test_id_zero_and_fallback_priority(self):
        for zero in (0, "0"):
            with self.subTest(zero=zero):
                self.assertEqual("0", preparation.find_existing_id(
                    {"ridx": zero, "qid": 99}, "fallback", keys=("ridx", "qid"),
                ))
        self.assertEqual("-7", preparation.find_existing_id(
            {"ridx": None, "qid": "  -7  "}, keys=("ridx", "qid"),
        ))
        self.assertEqual("fallback", preparation.find_existing_id(
            {"ridx": "  "}, "fallback", keys=("ridx",),
        ))

    def test_queries_keep_zero_in_json_and_jsonl(self):
        rows = [{"ridx": 0, "q": "zero fact", "crime": ["charge"]},
                {"ridx": -7, "q": "negative ID fact"}]
        with tempfile.TemporaryDirectory() as directory:
            for name, contents in (
                ("query.json", json.dumps(rows)),
                ("query.jsonl", "\n".join(json.dumps(row) for row in rows)),
            ):
                with self.subTest(name=name):
                    path = Path(directory) / name
                    path.write_text(contents, encoding="utf-8")
                    queries = preparation.load_queries(str(path))
                    self.assertEqual({"0", "-7"}, set(queries))
                    self.assertEqual("query_0", queries["0"]["case_id"])
                    self.assertEqual(["charge"], queries["0"]["charges"])

    def test_duplicate_query_id_fails(self):
        with tempfile.TemporaryDirectory() as directory:
            path = self.write_json(Path(directory) / "query.json",
                                   [{"ridx": 0, "q": "first"}, {"ridx": "0", "q": "second"}])
            with self.assertRaisesRegex(ValueError, "Duplicate query ID"):
                preparation.load_queries(path)

    def test_candidate_list_and_directory_keep_zero_ids(self):
        self.assertEqual(["0", "-1"], preparation.parse_candidate_value(
            [{"ridx": 0, "id": 8}, {"doc_id": -1}], {},
        ))
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.write_json(root / "wrong_query" / "wrong_doc.json",
                            {"query_id": 0, "qid": 99, "ridx": 0,
                             "id": 88, "raw_text": "candidate"})
            groups, cases = preparation.load_candidates([str(root)], {})
            self.assertEqual({"0": ["0"]}, groups)
            self.assertEqual("0", cases["0"]["case_id"])

    def test_qrels_list_keeps_zero_ids(self):
        with tempfile.TemporaryDirectory() as directory:
            path = self.write_json(Path(directory) / "labels.json",
                                   {"0": [{"case_id": 0, "doc_id": 99, "relevance": 3}]})
            self.assertEqual({"0": {"0": 3.0}}, preparation.load_qrels(path, {}))

    def test_prepared_queries_cannot_replace_candidate_records(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            candidate = {"case_id": "7", "raw_text": "candidate fact", "charges": ["A"]}
            query = {"case_id": "query_0", "ridx": 0, "path": "query_source.json",
                     "raw_text": "query fact", "charges": ["B"]}
            path = self.write_json(root / "prepared.json", [candidate, query])
            aliases = {"7": "7", "0": "0", "query_source.json": "7"}
            with contextlib.redirect_stdout(io.StringIO()):
                loaded = preparation.load_processed_cases([path], aliases)
            self.assertEqual({"7"}, set(loaded))
            self.assertEqual(candidate["raw_text"], loaded["7"]["raw_text"])
            self.assertEqual(candidate["charges"], loaded["7"]["charges"])

    def test_full_pool_keeps_unjudged_and_high_numbered_official_ids(self):
        candidates = [str(i) for i in range(100)]
        pairs = preparation.make_pairs_for_qids(
            ["0"], {"0": candidates}, {"0": {"0": 3, "50001": 3}},
            {cid: {} for cid in candidates + ["50001"]}, 1.0, 0, 42,
        )
        self.assertEqual(101, len(pairs))
        self.assertEqual(2, sum(row["label"] for row in pairs))
        self.assertTrue(all(row["case_id_a"] == "query_0" for row in pairs))
        self.assertEqual(3, next(row["relevance"] for row in pairs if row["case_id_b"] == "50001"))

    def test_explicit_legacy_cap_remains_reproducible(self):
        args = (["q"], {"q": [str(i) for i in range(100)]},
                {"q": {"0": 3, "1": 0}}, {str(i): {} for i in range(100)},
                1.0, 80, 42)
        first = preparation.make_pairs_for_qids(*args)
        self.assertEqual(first, preparation.make_pairs_for_qids(*args))
        self.assertEqual(81, len(first))
        self.assertIn("1", {row["case_id_b"] for row in first})

    def make_cli_fixture(self, root):
        queries = self.write_json(root / "query.json",
                                  [{"ridx": i, "q": f"query {i}"} for i in range(3)])
        candidates = self.write_json(root / "candidates.json",
                                     {str(i): list(range(100)) for i in range(3)})
        qrels = self.write_json(root / "labels.json", {str(i): {"0": 3} for i in range(3)})
        processed = root / "processed.jsonl"
        processed.write_text("\n".join(json.dumps(
            {"case_id": str(i), "raw_text": f"fact {i}", "charges": []},
        ) for i in range(100)), encoding="utf-8")
        corpus = root / "corpus"
        corpus.mkdir()
        return ["--queries", queries, "--candidates", candidates, "--qrels", qrels,
                "--processed_cases", str(processed), "--corpus", str(corpus),
                "--output_dir", str(root / "output")]

    def test_default_cli_preserves_complete_pool_and_records_protocol(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            argv = self.make_cli_fixture(root)
            with contextlib.redirect_stdout(io.StringIO()):
                preparation.main(argv)
            report = json.loads((root / "output" / "split_report.json").read_text(encoding="utf-8"))
            self.assertEqual(3, report["valid_query_count"])
            self.assertEqual({}, report["excluded_queries"])
            self.assertEqual(0, report["preparation"]["max_neg_per_query"])
            self.assertTrue(report["candidate_pool"]["complete"])
            self.assertEqual({"0": 100, "1": 100, "2": 100},
                             report["candidate_pool"]["output_count_by_query"])
            query_sets = [set(report["splits"][s + "_qids"]) for s in ("train", "val", "test")]
            self.assertEqual({"0", "1", "2"}, set.union(*query_sets))
            self.assertEqual(3, sum(map(len, query_sets)))
            self.assertEqual(300, sum(report["files"][s + "_pairs.jsonl"]
                                      for s in ("train", "val", "test")))
            before = {p.name: p.read_bytes() for p in (root / "output").iterdir()}
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                preparation.main(argv)
            self.assertEqual(before, {p.name: p.read_bytes() for p in (root / "output").iterdir()})

    def test_sampled_pool_is_marked_incomplete(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            argv = self.make_cli_fixture(root) + ["--max_neg_per_query", "80"]
            with contextlib.redirect_stdout(io.StringIO()) as log:
                preparation.main(argv)
            report = json.loads((root / "output" / "split_report.json").read_text(encoding="utf-8"))
            self.assertFalse(report["candidate_pool"]["complete"])
            self.assertEqual(81, report["files"]["train_pairs.jsonl"])
            self.assertEqual(100, report["files"]["val_pairs.jsonl"])
            self.assertEqual(100, report["files"]["test_pairs.jsonl"])
            self.assertIn("[WARN]", log.getvalue())

    def test_each_existing_output_prevents_any_write(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            argv = self.make_cli_fixture(root)
            output = root / "output"
            output.mkdir()
            for name in preparation.OUTPUT_FILES:
                with self.subTest(name=name):
                    existing = output / name
                    existing.write_bytes(b"existing experiment")
                    with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                        preparation.main(argv)
                    self.assertEqual([existing], list(output.iterdir()))
                    self.assertEqual(b"existing experiment", existing.read_bytes())
                    existing.unlink()

    def test_write_jsonl_itself_refuses_overwrite(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "pairs.jsonl"
            path.write_bytes(b"existing experiment")
            with self.assertRaises(FileExistsError):
                preparation.write_jsonl(path, [{"case_id_a": "query_0"}])
            self.assertEqual(b"existing experiment", path.read_bytes())

    def test_negative_sampling_cap_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            argv = self.make_cli_fixture(root) + ["--max_neg_per_query", "-1"]
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                preparation.main(argv)
            self.assertFalse((root / "output").exists())


if __name__ == "__main__":
    unittest.main()
