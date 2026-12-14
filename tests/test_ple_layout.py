from dataclasses import replace
import json
import unittest
from unittest.mock import patch

import torch
from torch._dynamo import config as dynamo_config

from model import EARLY_PLE_DIMS, MiniPLE, MiniPLEConfig, REDISTRIBUTED_PLE_DIMS
from muon import MuonAdamW


class PLELayoutTests(unittest.TestCase):
    def test_compiled_muon_handles_all_redistributed_shapes(self):
        config = MiniPLEConfig(
            vocab_size=32, max_seq_len=8, d_model=16, d_ff=32,
            n_heads=2, n_kv_heads=1, head_dim=4,
            ple_layer_dims=(3,) * 6 + (5,) * 6 + (7,) * 6,
        )
        model = MiniPLE(config)
        compile_count = 0

        def count_graph(graph, inputs):
            nonlocal compile_count
            compile_count += 1
            return graph.forward

        compile_kernel = torch.compile
        limit_name = "recompile_limit" if hasattr(dynamo_config, "recompile_limit") else "cache_size_limit"
        self.addCleanup(torch._dynamo.reset)
        with dynamo_config.patch({limit_name: 8}), patch(
            "muon.torch.compile", side_effect=lambda *args, **kwargs: compile_kernel(
                *args, **kwargs, backend=count_graph
            ),
        ):
            optimizer = MuonAdamW(
                model, lr=6e-4, muon_lr=8e-4, weight_decay=0.1, betas=(0.9, 0.95),
                compile_ns=True,
            )
            for parameter in model.parameters():
                parameter.grad = torch.ones_like(parameter)
            optimizer.step()
            self.assertEqual(compile_count, 12)
            optimizer.param_groups[0]["lr"] *= 0.5
            optimizer.step()
            self.assertEqual(compile_count, 12)

    def test_equal_parameter_budget(self):
        with torch.device("meta"):
            uniform = MiniPLE()
            redistributed = MiniPLE(MiniPLEConfig(ple_layer_dims=REDISTRIBUTED_PLE_DIMS))
        self.assertEqual(uniform.num_parameters(), 146_496_016)
        self.assertEqual(redistributed.num_parameters(), uniform.num_parameters())
        self.assertEqual(
            tuple(block.ple.gate.out_features for block in redistributed.blocks),
            REDISTRIBUTED_PLE_DIMS,
        )

    def test_early_layout_parameters_and_training(self):
        with torch.device("meta"):
            uniform = MiniPLE()
            early = MiniPLE(MiniPLEConfig(ple_layer_dims=EARLY_PLE_DIMS))
        self.assertEqual(early.num_parameters(), uniform.num_parameters())
        self.assertEqual(early.ple_dims, (80,) * 9 + (48,) * 9)
        cfg = MiniPLEConfig(vocab_size=32, max_seq_len=8, n_layers=2,
                            d_model=16, d_ff=32, n_heads=2, n_kv_heads=1,
                            head_dim=8, attention_pattern="GL", local_window=4,
                            ple_layer_dims=(5, 3), attn_backend="sdpa", loss_backend="chunked")
        restored = MiniPLEConfig.from_checkpoint(json.loads(json.dumps(cfg.checkpoint_config())))
        model = MiniPLE(restored)
        tokens = torch.arange(8).view(1, -1)
        changed = tokens.clone()
        changed[:, 4:] = 0
        model.eval()
        with torch.no_grad():
            self.assertTrue(torch.allclose(model(tokens)["logits"][:, :4], model(changed)["logits"][:, :4]))
        loss = model(tokens[:, :-1], tokens[:, 1:])
        self.assertTrue(torch.isfinite(loss).item())
        loss.backward()
        for block in model.blocks:
            grad = block.ple.gate.weight.grad
            self.assertTrue(torch.isfinite(grad).all().item())
            self.assertGreater(torch.count_nonzero(grad).item(), 0)
        restored_model = MiniPLE(restored)
        restored_model.load_state_dict(model.state_dict(), strict=True)
        self.assertTrue(torch.allclose(model(tokens)["logits"], restored_model(tokens)["logits"]))

    def test_legacy_config_and_redistributed_forward(self):
        uniform = MiniPLEConfig(
            vocab_size=32, max_seq_len=8, n_layers=3, d_model=16, d_ff=32,
            n_heads=2, n_kv_heads=1, head_dim=8, attention_pattern="GLG",
            local_window=4, ple_dim=4, attn_backend="sdpa", loss_backend="chunked",
        )
        tokens = torch.arange(8).view(1, -1)
        reference = MiniPLE(uniform)
        old_config = uniform.checkpoint_config()
        self.assertNotIn("ple_layer_dims", old_config)
        loaded = MiniPLE(MiniPLEConfig.from_checkpoint(old_config))
        loaded.load_state_dict(reference.state_dict(), strict=True)
        self.assertTrue(torch.equal(reference(tokens)["logits"], loaded(tokens)["logits"]))

        config = replace(uniform, ple_layer_dims=(2, 4, 6))
        config = MiniPLEConfig.from_checkpoint(json.loads(json.dumps(config.checkpoint_config())))
        candidate = MiniPLE(config)
        self.assertEqual(candidate.ple_dims, (2, 4, 6))
        self.assertEqual(candidate.num_parameters(), reference.num_parameters())
        loss = candidate(tokens[:, :-1], tokens[:, 1:])
        self.assertTrue(torch.isfinite(loss).item())
        loss.backward()
        for block in candidate.blocks:
            grad = block.ple.gate.weight.grad
            self.assertTrue(torch.isfinite(grad).all().item())
            self.assertGreater(torch.count_nonzero(grad).item(), 0)
        optimizer = MuonAdamW(
            candidate, lr=6e-4, muon_lr=8e-4, weight_decay=0.1, betas=(0.9, 0.95),
        )
        gate = candidate.blocks[-1].ple.gate.weight
        before = gate.detach().clone()
        optimizer.step()
        self.assertTrue(torch.isfinite(gate).all().item())
        self.assertFalse(torch.equal(before, gate))

    def test_invalid_layer_widths(self):
        for widths in ((48,), (0,) * 18, (True,) * 18):
            with self.subTest(widths=widths), self.assertRaisesRegex(ValueError, "ple_layer_dims"):
                MiniPLEConfig(ple_layer_dims=widths).validate()
