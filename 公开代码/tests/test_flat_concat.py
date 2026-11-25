"""Flat-input content, CPU gradients and serialization with a local text stub."""

import copy
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
try:
    import torch
except ImportError:
    torch = None


class SpecialTokenizer:
    cls_token_id = 49
    sep_token_id = 50
    pad_token_id = 0

    def __call__(self, text, max_length, **kwargs):
        values = [self.cls_token_id]
        values.extend(ord(char) % 48 + 1 for char in text[:max_length - 2])
        values.append(self.sep_token_id)
        ids = torch.tensor([values + [self.pad_token_id] * (max_length - len(values))])
        return {"input_ids": ids, "attention_mask": (ids != self.pad_token_id).long()}


@unittest.skipIf(torch is None, "Optional CPU tensor tests require torch")
class FlatConcatTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import test_node_interaction as tensor_tests
        tensor_tests.NodeInteractionTests.setUpClass()
        cls.fixture = tensor_tests.NodeInteractionTests()
        cls.tokenizer = SpecialTokenizer()

    def config(self):
        config = self.fixture.config("none")
        config.CASE_REPRESENTATION = "flat_concat"
        config.FLAT_MAX_SEQ_LEN = 64
        return config

    def legacy_visible_segments(self, case, config):
        from data import encode_case
        original = copy.deepcopy(config)
        original.CASE_REPRESENTATION = "nodes"
        encoded = encode_case(case, self.tokenizer, original)
        return [
            ids[mask.bool()].tolist() for ids, mask, valid in zip(
                encoded["node_input_ids"], encoded["node_attention_mask"], encoded["node_mask"]
            ) if valid
        ]

    def test_long_facts_and_multiple_charges_keep_exact_source_tokens(self):
        from data import encode_case
        config = self.config()
        case = {"case_id": "query_1", "raw_text": "F" * 500,
                "charges": ["alpha charge", "beta charge"]}
        original = self.legacy_visible_segments(case, config)
        expected = [self.tokenizer.cls_token_id]
        for ids in original:
            expected.extend(ids[1:])
        flat = encode_case(case, self.tokenizer, config)
        actual = flat["node_input_ids"][0, flat["node_attention_mask"][0].bool()].tolist()
        self.assertEqual(expected, actual)
        self.assertEqual(len(original), actual.count(self.tokenizer.sep_token_id))
        self.assertEqual((1, 64), tuple(flat["node_input_ids"].shape))
        self.assertEqual(1, flat["node_mask"].sum().item())
        self.assertFalse(flat["edge_mask"].any())
        self.assertFalse(flat["path_step_mask"].any())
        self.assertFalse(flat["element_mask"].any())

    def test_short_facts_preserve_labels_already_present_in_case_segment(self):
        from data import flat_concat_token_ids
        config = self.config()
        config.MAX_SEQ_LEN = 32
        case = {"case_id": "query_1", "raw_text": "F", "charges": ["A"]}
        original = self.legacy_visible_segments(case, config)
        expected = [self.tokenizer.cls_token_id] + [value for row in original for value in row[1:]]
        actual, count = flat_concat_token_ids(case, self.tokenizer, config)
        self.assertEqual(expected, actual)
        self.assertEqual(2, count)

    def test_node_cap_is_shared_and_flat_overflow_is_explicit(self):
        from data import flat_concat_token_ids
        config = self.config()
        case = {"case_id": "query_1", "raw_text": "long facts",
                "charges": ["A", "B", "C", "D", "E"]}
        ids, count = flat_concat_token_ids(case, self.tokenizer, config)
        self.assertEqual(config.MAX_NODES, count)
        expected = [self.tokenizer.cls_token_id] + [
            value for row in self.legacy_visible_segments(case, config) for value in row[1:]]
        self.assertEqual(expected, ids)
        config.FLAT_MAX_SEQ_LEN = 8
        with self.assertRaisesRegex(ValueError, "query_1.*no content was silently truncated"):
            flat_concat_token_ids(case, self.tokenizer, config)

    def test_missing_labels_are_retained_in_dataset(self):
        from data import LSEDataset
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            rows = [{"case_id": name, "raw_text": "facts", "charges": []} for name in ("a", "b")]
            (directory / "cases.jsonl").write_text(
                "\n".join(json.dumps(row) for row in rows), encoding="utf-8")
            (directory / "pairs.jsonl").write_text(
                json.dumps({"case_id_a": "a", "case_id_b": "b", "label": 1}), encoding="utf-8")
            dataset = LSEDataset(str(directory / "cases.jsonl"), str(directory / "pairs.jsonl"),
                                 self.tokenizer, self.config())
            self.assertEqual(2, len(dataset.case_map))
            self.assertEqual(1, len(dataset.pairs))

    def test_cpu_backward_shared_weights_and_no_separate_charge_nodes(self):
        from data import encode_case
        config = self.config()
        torch.manual_seed(42)
        flat = self.fixture.module.LSEMatchModel(config).eval()
        nodes = self.fixture.model("none")
        for name, value in nodes.state_dict().items():
            torch.testing.assert_close(value, flat.state_dict()[name], rtol=0, atol=0)
        self.assertEqual(nodes.parameter_counts(), flat.parameter_counts())
        encoded = encode_case({"case_id": "a", "raw_text": "facts", "charges": ["A"]},
                              self.tokenizer, config)
        case = {key: value.unsqueeze(0) for key, value in encoded.items()}
        result = flat(case, case)
        self.assertEqual((1,), tuple(result["match_logit"].shape))
        self.assertTrue(torch.isfinite(result["match_logit"]).all())
        self.assertEqual(0.0, result["a"]["path_vec"].abs().max().item())
        optimizer = torch.optim.AdamW(flat.parameters(), lr=1e-3)
        result["match_logit"].square().sum().backward()
        self.assertTrue(torch.isfinite(flat.graph_encoder.v.weight.grad).all())
        self.assertIsNone(flat.graph_encoder.q.weight.grad)
        self.assertIsNone(flat.path_encoder.score.weight.grad)
        self.assertTrue(all(p.grad is None for p in flat.text_encoder.parameters()))
        before = flat.match_head[0].weight.detach().clone()
        optimizer.step()
        self.assertGreater((before - flat.match_head[0].weight).abs().max().item(), 0)
        malformed = dict(case, node_mask=torch.zeros_like(case["node_mask"]))
        with self.assertRaisesRegex(ValueError, "one valid sequence"):
            flat(malformed, case)

    def test_loader_preserves_flat_mode_and_nondefault_budget(self):
        import config as config_module
        import eval_fusion
        from data import encode_case
        config = self.config()
        torch.manual_seed(42)
        flat = self.fixture.module.LSEMatchModel(config).eval()
        encoded = encode_case({"case_id": "a", "raw_text": "facts", "charges": ["A"]},
                              self.tokenizer, config)
        case = {key: value.unsqueeze(0) for key, value in encoded.items()}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "best.pt"
            torch.save({"model_state_dict": flat.state_dict(), "node_interaction": "none",
                        "input_mode": "raw_text+charges", "case_representation": "flat_concat",
                        "flat_max_seq_len": 64}, path)
            with mock.patch.dict(sys.modules, {"transformers": self.fixture.transformers,
                                               "lse_model": self.fixture.module}), \
                    mock.patch.object(config_module, "LSEConfig",
                                      return_value=self.fixture.config("none")), \
                    mock.patch.object(torch.cuda, "is_available", return_value=False):
                _, loaded_config, _, loaded = eval_fusion.load_model_checkpoint(str(path), None)
            self.assertEqual("flat_concat", loaded_config.CASE_REPRESENTATION)
            self.assertEqual(64, loaded_config.FLAT_MAX_SEQ_LEN)
            torch.testing.assert_close(flat(case, case)["match_logit"],
                                       loaded(case, case)["match_logit"], rtol=0, atol=0)

    def test_original_joint_objective_and_cpu_autocast_accept_flat_batches(self):
        from data import encode_case
        from losses import compute_lse_loss
        config = self.config()
        model = self.fixture.module.LSEMatchModel(config)
        query = {"case_id": "query_1", "raw_text": "query facts", "charges": ["A"]}
        candidates = [
            {"case_id": "1", "raw_text": "positive facts", "charges": ["A"]},
            {"case_id": "2", "raw_text": "negative facts", "charges": []},
        ]
        encoded_query = encode_case(query, self.tokenizer, config)
        encoded_candidates = [encode_case(case, self.tokenizer, config) for case in candidates]
        a = {key: torch.stack([value, value]) for key, value in encoded_query.items()}
        b = {key: torch.stack([case[key] for case in encoded_candidates]) for key in encoded_query}
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            outputs = model(a, b)
            loss, logs = compute_lse_loss(
                outputs, {"label": torch.tensor([1.0, 0.0]),
                          "case_id_a": ["query_1", "query_1"],
                          "pair_type": ["positive", "easy_negative"]}, config)
        self.assertTrue(torch.isfinite(loss))
        self.assertEqual(1, logs["ranking_pair_count"])
        self.assertEqual(0, logs["element_cl"])
        self.assertEqual(0, logs["path_cl"])
        loss.backward()
        self.assertTrue(torch.isfinite(model.match_head[0].weight.grad).all())
        optimizer.step()

    def test_runtime_input_audit_uses_all_required_cases(self):
        import run_lecard_nested_cv as cv
        import test_nested_cv as cv_tests
        with tempfile.TemporaryDirectory() as directory:
            args, groups, _, sources, _, _, _ = cv_tests.NestedCVTests().fixture(Path(directory))
            args.node_interaction = "none"
            args.case_representation = "flat_concat"
            args.output_dir = Path(directory) / "flat_run"
            output, manifest = cv.prepare_run(args, groups, sources)
            transformers = types.ModuleType("transformers")
            transformers.AutoTokenizer = types.SimpleNamespace(
                from_pretrained=lambda _: self.tokenizer)
            with mock.patch.dict(sys.modules, {"transformers": transformers}):
                report = cv.audit_flat_inputs(args, output, manifest, groups)
            self.assertEqual(17, report["case_count"])
            self.assertEqual(0, report["overflow_count"])
            self.assertEqual(0, report["max_charge_segments"])

    def test_facts_only_keeps_the_exact_visible_fact_prefix(self):
        from data import build_case_text_by_mode, flat_concat_token_ids, tokenize_text
        for facts in ("F", "long facts " * 100):
            with self.subTest(facts=facts[:10]):
                config = self.config()
                config.MAX_SEQ_LEN = 32
                case = {"case_id": "query_1", "raw_text": facts,
                        "charges": ["ChargeWord", "OtherCharge"]}
                original = self.legacy_visible_segments(case, config)
                charged, _ = flat_concat_token_ids(case, self.tokenizer, config)
                config.INPUT_MODE = "raw_text"
                ids, count = flat_concat_token_ids(case, self.tokenizer, config)
                expected, mask = tokenize_text(
                    self.tokenizer, build_case_text_by_mode(case, "raw_text"), config.MAX_SEQ_LEN)
                self.assertEqual(expected[mask.bool()].tolist(), ids)
                self.assertEqual(original[0][1:len(ids) - 1], ids[1:-1])
                self.assertEqual(1, count)
                self.assertLess(len(ids), len(charged))
                self.assertLessEqual(len(ids), config.MAX_SEQ_LEN)

    def test_facts_ignore_added_metadata_but_keep_natural_legal_words(self):
        from data import flat_concat_token_ids
        config = self.config()
        config.INPUT_MODE = "raw_text"
        config.MAX_SEQ_LEN = 32
        case = {"case_id": "a", "raw_text": "ChargeWord facts", "charges": ["A"]}
        expected = flat_concat_token_ids(case, self.tokenizer, config)
        for labels in ([], ["B"], ["C", "D", "E", "F"], [""]):
            changed = dict(case, charges=labels, laws=[{"article": "law"}],
                           constitutive_elements=[{"element_name": "element"}])
            self.assertEqual(expected, flat_concat_token_ids(changed, self.tokenizer, config))
        case["raw_text"] = "different natural facts"
        self.assertNotEqual(expected, flat_concat_token_ids(case, self.tokenizer, config))

    def test_facts_without_added_charges_match_previous_flat_input(self):
        from data import flat_concat_token_ids
        config = self.config()
        case = {"case_id": "a", "raw_text": "facts", "charges": []}
        charged = flat_concat_token_ids(case, self.tokenizer, config)
        config.INPUT_MODE = "raw_text"
        self.assertEqual(charged, flat_concat_token_ids(case, self.tokenizer, config))

    def test_mismatched_fact_tokenization_fails_instead_of_changing_content(self):
        import data
        config = self.config()
        config.INPUT_MODE = "raw_text"
        case = {"case_id": "query_1", "raw_text": "F", "charges": ["A"]}
        original = data.tokenize_text
        reference_text = data.build_case_text_by_mode(case, "raw_text+charges")

        def mismatched(tokenizer, text, max_len):
            ids, mask = original(tokenizer, text, max_len)
            if text == reference_text:
                ids[1] = ids[1] % 48 + 1
            return ids, mask

        with mock.patch.object(data, "tokenize_text", side_effect=mismatched):
            with self.assertRaisesRegex(ValueError, "Fact token prefix mismatch.*query_1"):
                data.flat_concat_token_ids(case, self.tokenizer, config)

    def test_facts_only_has_identical_parameters_real_gradients_and_loader(self):
        import config as config_module
        import eval_fusion
        from data import encode_case
        config = self.config()
        torch.manual_seed(42)
        charged_model = self.fixture.module.LSEMatchModel(config).eval()
        config.INPUT_MODE = "raw_text"
        torch.manual_seed(42)
        model = self.fixture.module.LSEMatchModel(config).eval()
        self.assertEqual(charged_model.parameter_counts(), model.parameter_counts())
        for name, value in charged_model.state_dict().items():
            torch.testing.assert_close(value, model.state_dict()[name], rtol=0, atol=0)
        encoded = encode_case({"case_id": "a", "raw_text": "facts", "charges": ["A"]},
                              self.tokenizer, config)
        case = {key: value.unsqueeze(0) for key, value in encoded.items()}
        outputs = model(case, case)
        outputs["match_logit"].square().sum().backward()
        self.assertTrue(torch.isfinite(model.proj.weight.grad).all())
        self.assertIsNone(model.graph_encoder.q.weight.grad)
        self.assertTrue(all(p.grad is None for p in model.text_encoder.parameters()))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "best.pt"
            torch.save({"model_state_dict": model.state_dict(), "node_interaction": "none",
                        "input_mode": "raw_text", "case_representation": "flat_concat",
                        "flat_max_seq_len": 64}, path)
            with mock.patch.dict(sys.modules, {"transformers": self.fixture.transformers,
                                               "lse_model": self.fixture.module}), \
                    mock.patch.object(config_module, "LSEConfig",
                                      side_effect=lambda: copy.deepcopy(config)), \
                    mock.patch.object(torch.cuda, "is_available", return_value=False):
                _, loaded_config, _, loaded = eval_fusion.load_model_checkpoint(str(path), None)
                with self.assertRaisesRegex(ValueError, "flat input mode"):
                    eval_fusion.load_model_checkpoint(str(path), "raw_text+charges")
            self.assertEqual("raw_text", loaded_config.INPUT_MODE)
            torch.testing.assert_close(outputs["match_logit"],
                                       loaded(case, case)["match_logit"], rtol=0, atol=0)

    def test_facts_runtime_audit_reports_source_missing_labels_and_removals(self):
        import run_lecard_nested_cv as cv
        import test_nested_cv as cv_tests
        with tempfile.TemporaryDirectory() as directory:
            args, _, _, _, _, _, _ = cv_tests.NestedCVTests().fixture(Path(directory))
            rows = list(cv.case_rows(args.data_dir / "cases.jsonl"))
            rows[0]["charges"] = ["A"]
            (args.data_dir / "cases.jsonl").write_text(
                "\n".join(json.dumps(row) for row in rows), encoding="utf-8")
            groups, _, sources = cv.load_inputs(args.data_dir)
            args.node_interaction = "none"
            args.case_representation = "flat_concat"
            args.input_mode = "raw_text"
            args.output_dir = Path(directory) / "facts_run"
            output, manifest = cv.prepare_run(args, groups, sources)
            transformers = types.ModuleType("transformers")
            transformers.AutoTokenizer = types.SimpleNamespace(
                from_pretrained=lambda _: self.tokenizer)
            with mock.patch.dict(sys.modules, {"transformers": transformers}):
                report = cv.audit_flat_inputs(args, output, manifest, groups)
            self.assertEqual(17, report["fact_prefix_checked_case_count"])
            self.assertEqual(16, report["missing_charge_case_count"])
            self.assertEqual(0, report["max_charge_segments"])
            self.assertEqual(0, report["additional_fact_token_count"])
            self.assertEqual(1, report["cases_with_removed_input_tokens"])
            self.assertGreater(report["removed_input_tokens_including_separators"], 0)


if __name__ == "__main__":
    unittest.main()
