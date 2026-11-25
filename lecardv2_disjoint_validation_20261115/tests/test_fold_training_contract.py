"""Exercise trainer control flow with a simulated backend, without torch installed."""

import ast
import contextlib
import io
import os
import pickle
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from eval_fusion import resolve_node_interaction, validate_case_layout


class FoldTrainingContractTests(unittest.TestCase):
    def fixture(self, root, scores=(0.5, 0.4, 0.6)):
        events = []
        values = iter(scores)
        for name in ("cases", "train", "val", "test"):
            (root / f"{name}.jsonl").write_text("{}\n", encoding="utf-8")
        config = SimpleNamespace(
            CASES_JSONL=str(root / "cases.jsonl"), TRAIN_PAIRS=str(root / "train.jsonl"),
            VAL_PAIRS=str(root / "val.jsonl"), TEST_PAIRS=str(root / "test.jsonl"),
            MODEL_NAME="fake-model", INPUT_MODE="raw_text+charges", PIN_MEMORY=False,
            PERSISTENT_WORKERS=False, NUM_WORKERS=0, POS_WEIGHT=1.0,
            BATCH_SIZE=2, USE_QUERY_BATCH_SAMPLER=False, DROP_LAST=False,
            LR=2e-5, WEIGHT_DECAY=0.01, USE_AMP=False,
            PRIMARY_METRIC="ndcg@10", PRIMARY_METRIC_MODE="max",
            EARLY_STOPPING_PATIENCE=3, EARLY_STOPPING_MIN_DELTA=0.0, EPOCHS=2,
        )

        class Dataset:
            def __init__(self, cases, pairs, *args, **kwargs):
                events.append(("dataset", Path(pairs).name))
                self.pairs = [{"label": 1.0}, {"label": 0.0}]
                self.encoded_cases = {}

            def __len__(self):
                return len(self.pairs)

        class Model:
            def __init__(self, config):
                pass

            def to(self, device):
                return self

            def parameters(self):
                return []

            def parameter_counts(self):
                return {"total": 1, "registered_trainable": 1}

            def state_dict(self):
                return {"fake_weight": 1}

            def load_state_dict(self, state):
                events.append(("load_model", state))

        class Optimizer:
            def state_dict(self):
                return {"fake_optimizer": 1}

            def load_state_dict(self, state):
                events.append(("load_optimizer", state))

        def train_epoch(*args):
            events.append(("train_epoch",))
            return {"loss": 0.1, "ranking_pair_count": 1, "ranking_active_batches": 1,
                    "ranking_active_batch_ratio": 1.0, "avg_ranking_pairs_per_batch": 1.0}

        def evaluate(*args, **kwargs):
            return {"ndcg@10": next(values), "best_threshold": 0.5}, None

        def save(value, path):
            with Path(path).open("wb") as stream:
                pickle.dump(value, stream)

        def load(path, **kwargs):
            with Path(path).open("rb") as stream:
                return pickle.load(stream)

        namespace = {
            "Path": Path, "math": __import__("math"), "json": __import__("json"), "os": os,
            "torch": SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False),
                                     optim=SimpleNamespace(AdamW=lambda *a, **k: Optimizer()), load=load),
            "AutoTokenizer": SimpleNamespace(from_pretrained=lambda _: None),
            "LSEDataset": Dataset, "LSEMatchModel": Model,
            "DataLoader": lambda *a, **k: None, "lse_collate_fn": None,
            "print_dataset_stats": lambda *a: None, "count_pairs": lambda _: (1, 1, 0, 1, 1),
            "train_one_epoch": train_epoch, "evaluate": evaluate,
            "format_metric_list": lambda *a: "",
            "checkpoint_rng_state": lambda: {"fake_rng": 42},
            "restore_checkpoint_rng": lambda state: events.append(("restore_rng", state)),
            "save_checkpoint_atomic": save,
            "resolve_node_interaction": resolve_node_interaction,
            "validate_case_layout": validate_case_layout,
        }
        source = ast.parse((ROOT / "train_lse.py").read_text(encoding="utf-8-sig"))
        function = next(node for node in source.body if isinstance(node, ast.FunctionDef)
                        and node.name == "train_and_evaluate")
        exec(compile(ast.Module(body=[function], type_ignores=[]), "train_lse.py", "exec"), namespace)
        return config, events, namespace["train_and_evaluate"], load

    def test_test_dataset_is_never_loaded_and_checkpoints_record_provenance(self):
        with tempfile.TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()):
            root = Path(directory)
            config, events, train, load = self.fixture(root)
            proof = {"run_id": "one-run", "fold_index": 1}
            train(config, "cpu", root, "fold", skip_test=True, run_provenance=proof)
            self.assertEqual([("dataset", "train.jsonl"), ("dataset", "val.jsonl")],
                             [e for e in events if e[0] == "dataset"])
            for name in ("best.pt", "latest.pt"):
                checkpoint = load(root / "fold" / name)
                self.assertEqual(proof, checkpoint["run_provenance"])
                self.assertEqual({"fake_rng": 42}, checkpoint["rng_state"])
                self.assertEqual("full", checkpoint["node_interaction"])
            self.assertEqual(0, load(root / "fold" / "best.pt")["best_epoch"])
            self.assertFalse((root / "fold" / "test_report.json").exists())

    def test_resume_rejects_other_fold_and_restores_own_state(self):
        with tempfile.TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()):
            root = Path(directory)
            config, events, train, _ = self.fixture(root)
            proof = {"run_id": "run", "fold_index": 1}
            train(config, "cpu", root, "fold", skip_test=True, run_provenance=proof)
            latest = root / "fold" / "latest.pt"
            config.EPOCHS = 3
            with self.assertRaisesRegex(ValueError, "does not belong"):
                train(config, "cpu", root, "fold", resume=latest, skip_test=True,
                      run_provenance={"run_id": "run", "fold_index": 2})
            self.assertFalse(any(e[0] == "load_model" for e in events))
            train(config, "cpu", root, "fold", resume=latest, skip_test=True, run_provenance=proof)
            self.assertEqual(3, sum(e[0] == "train_epoch" for e in events))
            self.assertTrue(any(e[0] == "restore_rng" for e in events))
            self.assertTrue(any(e[0] == "load_optimizer" for e in events))

    def test_early_stopped_fold_does_not_train_an_extra_epoch_on_resume(self):
        with tempfile.TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()):
            root = Path(directory)
            config, events, train, _ = self.fixture(root)
            config.EARLY_STOPPING_PATIENCE = 1
            proof = {"run_id": "run", "fold_index": 1}
            train(config, "cpu", root, "fold", skip_test=True, run_provenance=proof)
            config.EPOCHS = 8
            train(config, "cpu", root, "fold", resume=root / "fold" / "latest.pt",
                  skip_test=True, run_provenance=proof)
            self.assertEqual(2, sum(e[0] == "train_epoch" for e in events))

    def test_external_initialization_is_forbidden_in_isolated_training(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config, _, train, _ = self.fixture(root)
            with self.assertRaisesRegex(ValueError, "forbids initialization"):
                train(config, "cpu", root, "fold", init_checkpoint="legacy.pt",
                      skip_test=True, run_provenance={"fold_index": 1})

    def test_no_interaction_checkpoints_keep_architecture_metadata(self):
        with tempfile.TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()):
            root = Path(directory)
            config, _, train, load = self.fixture(root)
            config.NODE_INTERACTION = "none"
            train(config, "cpu", root, "fold", skip_test=True, run_provenance={"fold_index": 1})
            for name in ("best.pt", "latest.pt", "final.pt"):
                checkpoint = load(root / "fold" / name)
                self.assertEqual("none", resolve_node_interaction(checkpoint))
                self.assertIn("model_state_dict", checkpoint)
                self.assertEqual({"total": 1, "registered_trainable": 1},
                                 checkpoint["parameter_counts"])

    def test_resume_rejects_different_architecture_even_with_same_provenance(self):
        with tempfile.TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()):
            root = Path(directory)
            config, events, train, _ = self.fixture(root)
            proof = {"fold_index": 1}
            train(config, "cpu", root, "fold", skip_test=True, run_provenance=proof)
            config.NODE_INTERACTION = "none"
            with self.assertRaisesRegex(ValueError, "different node interaction"):
                train(config, "cpu", root, "fold", resume=root / "fold" / "latest.pt",
                      skip_test=True, run_provenance=proof)
            self.assertFalse(any(e[0] == "load_model" for e in events))

    def test_flat_checkpoints_and_budget_are_not_silently_restored_as_nodes(self):
        with tempfile.TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()):
            root = Path(directory)
            config, events, train, load = self.fixture(root)
            config.NODE_INTERACTION = "none"
            config.CASE_REPRESENTATION = "flat_concat"
            config.FLAT_MAX_SEQ_LEN = 256
            proof = {"fold_index": 1}
            train(config, "cpu", root, "fold", skip_test=True, run_provenance=proof)
            for name in ("best.pt", "latest.pt", "final.pt"):
                checkpoint = load(root / "fold" / name)
                self.assertEqual("flat_concat", checkpoint["case_representation"])
                self.assertEqual(256, checkpoint["flat_max_seq_len"])
            config.CASE_REPRESENTATION = "nodes"
            with self.assertRaisesRegex(ValueError, "different case representation"):
                train(config, "cpu", root, "fold", resume=root / "fold" / "latest.pt",
                      skip_test=True, run_provenance=proof)
            config.CASE_REPRESENTATION = "flat_concat"
            config.FLAT_MAX_SEQ_LEN = 512
            with self.assertRaisesRegex(ValueError, "different flat sequence budget"):
                train(config, "cpu", root, "fold", resume=root / "fold" / "latest.pt",
                      skip_test=True, run_provenance=proof)
            self.assertFalse(any(e[0] == "load_model" for e in events))

    def test_facts_only_checkpoint_cannot_resume_as_charged_flat(self):
        with tempfile.TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()):
            root = Path(directory)
            config, events, train, load = self.fixture(root)
            config.NODE_INTERACTION = "none"
            config.CASE_REPRESENTATION = "flat_concat"
            config.FLAT_MAX_SEQ_LEN = 256
            config.INPUT_MODE = "raw_text"
            proof = {"fold_index": 1}
            train(config, "cpu", root, "fold", skip_test=True, run_provenance=proof)
            for name in ("best.pt", "latest.pt", "final.pt"):
                self.assertEqual("raw_text", load(root / "fold" / name)["input_mode"])
            config.INPUT_MODE = "raw_text+charges"
            with self.assertRaisesRegex(ValueError, "flat input mode"):
                train(config, "cpu", root, "fold", resume=root / "fold" / "latest.pt",
                      skip_test=True, run_provenance=proof)
            self.assertFalse(any(e[0] == "load_model" for e in events))


if __name__ == "__main__":
    unittest.main()
