"""CPU tensor checks; the text backbone is a local stub, not a pretrained model."""

import importlib.util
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


@unittest.skipIf(torch is None, "Optional CPU tensor tests require torch")
class NodeInteractionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        class TinyEncoder(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.embedding = torch.nn.Embedding(64, 8)

            def forward(self, ids, attention_mask):
                hidden = self.embedding(ids) * attention_mask.unsqueeze(-1)
                return types.SimpleNamespace(
                    last_hidden_state=hidden + hidden.mean(dim=1, keepdim=True))

        class TinyTokenizer:
            def __call__(self, text, max_length, **kwargs):
                values = [ord(c) % 63 + 1 for c in text[:max_length]]
                ids = torch.tensor([values + [0] * (max_length - len(values))])
                return {"input_ids": ids, "attention_mask": (ids != 0).long()}

        cls.transformers = types.ModuleType("transformers")
        cls.transformers.AutoModel = types.SimpleNamespace(
            from_pretrained=lambda _: TinyEncoder())
        cls.transformers.AutoTokenizer = types.SimpleNamespace(
            from_pretrained=lambda _: TinyTokenizer())
        cls.tokenizer = TinyTokenizer()
        spec = importlib.util.spec_from_file_location("isolated_lse_model", ROOT / "lse_model.py")
        cls.module = importlib.util.module_from_spec(spec)
        with mock.patch.dict(sys.modules, {"transformers": cls.transformers}):
            spec.loader.exec_module(cls.module)

    def layer(self, interaction="full"):
        torch.manual_seed(42)
        return self.module.RelationGraphTransformerLayer(
            8, 3, heads=4, dropout=0.0, interaction=interaction).eval()

    def inputs(self):
        torch.manual_seed(17)
        return (
            torch.randn(2, 3, 8),
            torch.tensor([[True, True, False], [True, True, True]]),
            torch.tensor([[[0, 1], [1, 0]], [[0, 2], [2, 1]]]),
            torch.tensor([[1, 2], [0, 1]]),
            torch.ones(2, 2, dtype=torch.bool),
        )

    def config(self, interaction):
        from config import LSEConfig
        config = LSEConfig()
        config.MODEL_NAME = "local-test-stub"
        config.INPUT_MODE = "raw_text+charges"
        config.NODE_INTERACTION = interaction
        config.HIDDEN_SIZE = config.NODE_DIM = 8
        config.DROPOUT = 0.0
        config.MAX_NODES = config.MAX_EDGES = 4
        config.MAX_PATHS = config.MAX_PATH_LEN = 1
        config.MAX_SEQ_LEN = 8
        return config

    def model(self, interaction):
        torch.manual_seed(42)
        return self.module.LSEMatchModel(self.config(interaction)).eval()

    def cases(self, config):
        from data import encode_case
        rows = [
            {"case_id": "query_1", "raw_text": "first facts", "charges": ["charge A"]},
            {"case_id": "query_2", "raw_text": "other facts", "charges": []},
        ]
        encoded = [encode_case(row, self.tokenizer, config) for row in rows]
        return {key: torch.stack([row[key] for row in encoded]) for key in encoded[0]}

    def test_full_matches_original_attention_equations(self):
        layer = self.layer()
        x, mask, edges, relations, edge_mask = self.inputs()
        batch, nodes, dim = x.shape
        q, k, v = [projection(x).view(batch, nodes, layer.heads, layer.head_dim)
                   .transpose(1, 2) for projection in (layer.q, layer.k, layer.v)]
        logits = q @ k.transpose(-1, -2) / layer.head_dim ** 0.5
        bias = torch.zeros_like(logits)
        for b in range(batch):
            for e in edge_mask[b].nonzero(as_tuple=False).view(-1):
                bias[b, :, edges[b, 0, e], edges[b, 1, e]] += layer.rel_bias(relations[b, e])
        weights = torch.softmax((logits + bias).masked_fill(
            ~mask[:, None, None, :], -1e4), dim=-1)
        message = (weights @ v).transpose(1, 2).contiguous().view(batch, nodes, dim)
        expected = layer.norm1(x + layer.dropout(layer.o(message)))
        expected = layer.norm2(expected + layer.dropout(layer.ffn(expected)))
        torch.testing.assert_close(layer(*self.inputs()), expected, rtol=0, atol=0)

    def test_shared_parameter_initialization_is_identical(self):
        models = [self.model(mode) for mode in ("full", "none")]
        self.assertEqual(list(models[0].state_dict()), list(models[1].state_dict()))
        for key, value in models[0].state_dict().items():
            torch.testing.assert_close(value, models[1].state_dict()[key], rtol=0, atol=0)
        full, none = [model.parameter_counts() for model in models]
        self.assertEqual(full["total"], none["total"])
        self.assertEqual(2 * (8 * 8 + 8) + 8 * 4, none["disabled_attention"])
        self.assertEqual(none["disabled_attention"],
                         full["registered_trainable"] - none["registered_trainable"])

    def test_other_nodes_and_edges_cannot_affect_a_node_without_interaction(self):
        x, mask, edges, relations, edge_mask = self.inputs()
        changed = x.clone()
        changed[:, 1, :] += torch.arange(8)
        for mode in ("full", "none"):
            layer = self.layer(mode)
            before = layer(x, mask, edges, relations, edge_mask)[:, 0]
            after = layer(changed, mask, edges, relations, edge_mask)[:, 0]
            if mode == "none":
                torch.testing.assert_close(before, after, rtol=0, atol=0)
                torch.testing.assert_close(
                    layer(x, mask, edges, relations, edge_mask),
                    layer(x, mask, edges, relations, torch.zeros_like(edge_mask)),
                    rtol=0, atol=0)
            else:
                self.assertGreater((before - after).abs().max().item(), 1e-5)

    def test_one_valid_node_reduces_full_attention_to_nodewise_transform(self):
        x, mask, edges, relations, edge_mask = self.inputs()
        mask[:, 1:] = False
        full = self.layer("full")(x, mask, edges, relations, edge_mask)
        none = self.layer("none")(x, mask, edges, relations, edge_mask)
        torch.testing.assert_close(full[:, 0], none[:, 0])

    def test_identical_encoded_inputs_padding_and_real_backward(self):
        full, none = self.model("full"), self.model("none")
        case = self.cases(full.config)
        other = self.cases(none.config)
        for key in case:
            torch.testing.assert_close(case[key], other[key], rtol=0, atol=0)
        output = none(case, case)
        self.assertEqual((2,), tuple(output["match_logit"].shape))
        self.assertTrue(torch.isfinite(output["match_logit"]).all())
        self.assertFalse(output["a"]["has_element"].any())
        self.assertFalse(output["a"]["has_path"].any())
        changed = {key: value.clone() for key, value in case.items()}
        changed["node_input_ids"][~case["node_mask"]] = 17
        torch.testing.assert_close(output["match_logit"], none(changed, changed)["match_logit"])
        optimizer = torch.optim.AdamW(none.parameters(), lr=1e-3)
        output["match_logit"].square().sum().backward()
        for prefix in ("v", "o", "ffn", "norm1", "norm2"):
            for parameter in getattr(none.graph_encoder, prefix).parameters():
                self.assertIsNotNone(parameter.grad)
                self.assertTrue(torch.isfinite(parameter.grad).all())
        for prefix in ("q", "k", "rel_bias"):
            for parameter in getattr(none.graph_encoder, prefix).parameters():
                self.assertFalse(parameter.requires_grad)
                self.assertIsNone(parameter.grad)
        self.assertTrue(all(p.grad is None for p in none.text_encoder.parameters()))
        before = none.graph_encoder.v.weight.detach().clone()
        optimizer.step()
        self.assertGreater((before - none.graph_encoder.v.weight).abs().max().item(), 0)
        self.assertTrue(torch.isfinite(none(case, case)["match_logit"]).all())

    def test_checkpoint_loader_restores_nondefault_architecture(self):
        import config
        import eval_fusion
        original = self.model("none")
        case = self.cases(original.config)
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "best.pt"
            torch.save({"model_state_dict": original.state_dict(),
                        "input_mode": "raw_text+charges", "node_interaction": "none"}, checkpoint)
            with mock.patch.dict(sys.modules, {
                "transformers": self.transformers, "lse_model": self.module,
            }), mock.patch.object(config, "LSEConfig", return_value=original.config), \
                    mock.patch.object(torch.cuda, "is_available", return_value=False):
                _, _, _, restored = eval_fusion.load_model_checkpoint(str(checkpoint), None)
            self.assertEqual("none", restored.graph_encoder.interaction)
            torch.testing.assert_close(original(case, case)["match_logit"],
                                       restored(case, case)["match_logit"], rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
