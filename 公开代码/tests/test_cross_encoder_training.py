"""CPU training and best-model serialization with a tiny local encoder stub."""

import contextlib
import io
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

import run_cross_encoder_nested_cv as runner
import test_cross_encoder_nested_cv as fixtures


@contextlib.contextmanager
def temporary_module(name, module):
    previous = sys.modules.get(name)
    sys.modules[name] = module
    try:
        yield
    finally:
        if previous is None:
            sys.modules.pop(name, None)
        else:
            sys.modules[name] = previous


class TinyTokenizer:
    def __call__(self, a, b, padding, truncation, max_length, return_tensors):
        assert padding and truncation and return_tensors == "pt"
        rows = []
        for left, right in zip(a, b):
            first = [ord(c) % 29 + 1 for c in left]
            second = [ord(c) % 29 + 1 for c in right]
            while len(first) + len(second) + 3 > max_length:
                (first if len(first) >= len(second) else second).pop()
            rows.append([31] + first + [30] + second + [30])
        length = max(map(len, rows))
        ids = torch.tensor([r + [0] * (length - len(r)) for r in rows])
        return {"input_ids": ids, "attention_mask": (ids != 0).long()}

    def save_pretrained(self, path):
        runner.save_json(Path(path) / "tokenizer_config.json", {"test_stub": True})


@unittest.skipIf(torch is None, "Optional CPU tests require torch")
class CrossEncoderTrainingTests(unittest.TestCase):
    def test_real_cpu_training_saves_best_history_and_scores_on_locked_roles(self):
        import train_cross_encoder as ce

        class TinyModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.embedding = torch.nn.Embedding(32, 4)
                self.classifier = torch.nn.Linear(4, 1)
                self.config = types.SimpleNamespace(max_position_embeddings=512)

            def forward(self, input_ids, attention_mask):
                mask = attention_mask.unsqueeze(-1)
                pooled = (self.embedding(input_ids) * mask).sum(1) / mask.sum(1)
                return types.SimpleNamespace(logits=self.classifier(pooled))

            def save_pretrained(self, path):
                folder = Path(path)
                folder.mkdir(parents=True, exist_ok=True)
                runner.save_json(folder / "config.json", {
                    "model_type": "bert", "architectures": ["TinyTestClassifier"],
                })
                torch.save(self.state_dict(), folder / "model.safetensors")

        initial_states = []

        def loader(path, device, num_labels=1):
            model = TinyModel().to(device)
            if (Path(path) / "cross_encoder_meta.json").exists():
                model.load_state_dict(torch.load(
                    Path(path) / "model.safetensors", map_location=device, weights_only=True))
            else:
                initial_states.append({k: v.detach().clone() for k, v in model.state_dict().items()})
            return TinyTokenizer(), model

        with tempfile.TemporaryDirectory() as directory, \
                contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            setup = fixtures.CrossEncoderCVTests()
            args, groups, rows, sources = setup.fixture(Path(directory))
            args.no_amp = True
            output, manifest, model_record = setup.prepare(args, groups, rows, sources)
            transformers_stub = types.SimpleNamespace(__version__="test-stub")
            with mock.patch.object(ce, "load_cross_encoder", side_effect=loader), \
                    temporary_module("transformers", transformers_stub):
                for fold in manifest["folds"][:2]:
                    result = runner.run_fold(args, output, manifest, fold, groups, model_record)
                    folder = output / f"fold_{fold['fold_index']}"
                    meta = runner.read_json(folder / "best_model" / "cross_encoder_meta.json")
                    history = runner.read_json(folder / "history.json")
                    self.assertEqual(result["provenance"], meta["run_provenance"])
                    self.assertEqual(2, len(history["history"]))
                    self.assertEqual(history["best_metric"], result["training"]["best_metric"])
                    self.assertEqual("cpu", result["training"]["environment"]["device"])
                    scores = runner.read_json(folder / "test_scores.json")["scores"]
                    self.assertEqual(set(fold["roles"]["test"]), set(scores))
                    self.assertFalse((folder / "calibration_scores.json").exists())
                    saved = torch.load(folder / "best_model" / "model.safetensors", weights_only=True)
                    self.assertTrue(any(not torch.equal(saved[k], initial_states[-1][k]) for k in saved))
            self.assertEqual(2, len(initial_states))
            for key in initial_states[0]:
                self.assertTrue(torch.equal(initial_states[0][key], initial_states[1][key]))

    def test_training_history_is_written_even_on_early_stop_and_legacy_meta_is_unchanged(self):
        import train_cross_encoder as ce

        for metadata in (None, {"run_id": "test", "fold_index": 1}):
            with self.subTest(metadata=metadata), tempfile.TemporaryDirectory() as directory, \
                    contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                args = types.SimpleNamespace(
                    lr=2e-5, weight_decay=0.01, no_amp=True, epochs=8, batch_size=2,
                    max_length=512, max_chars_per_case=1200, accumulation_steps=1,
                    eval_batch_size=2, primary_metric="ndcg@10", patience=1, model_name="stub",
                )
                model = torch.nn.Linear(2, 1)
                captured = []
                metrics = iter([0.7, 0.6])
                with mock.patch.object(ce, "train_one_epoch", return_value=0.3), \
                        mock.patch.object(ce, "evaluate_cross_encoder", side_effect=lambda *a: (
                            {"ndcg@10": next(metrics)}, {}, {})), \
                        mock.patch.object(ce, "save_model", side_effect=lambda *a: captured.append(a[-1])), \
                        mock.patch.object(ce, "load_cross_encoder", return_value=(None, model)):
                    state = ce.train_with_validation(
                        args, model, None, {}, {}, ["train"], {}, ["val"], torch.device("cpu"),
                        directory, "test", run_metadata=metadata)
                self.assertEqual(1, state["best_epoch"])
                self.assertEqual(2, len(state["history"]))
                if metadata is None:
                    self.assertEqual({
                        "model_name", "best_epoch", "primary_metric", "best_metric",
                        "max_length", "max_chars_per_case",
                    }, set(captured[0]))
                    self.assertFalse((Path(directory) / "history.json").exists())
                else:
                    history = runner.read_json(Path(directory) / "history.json")
                    self.assertEqual(2, len(history["history"]))
                    self.assertEqual(metadata, captured[0]["run_provenance"])


if __name__ == "__main__":
    unittest.main()
