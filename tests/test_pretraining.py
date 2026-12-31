"""Tests for cross-shard loading and the configurable pretraining baseline."""

import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from model import ModelConfig, TinyDecoderLM
from optimizer import CosineWithWarmup
from config import OptimizerConfig
from pretrain_data import ShardedTokenDataset, StatefulDistributedSampler, build_dataloader


class PretrainingTests(unittest.TestCase):
    def make_data(self, root):
        token_root = root / "tokenized"
        (token_root / "train").mkdir(parents=True)
        shards = []
        for index, values in enumerate(([10, 11, 12], [13, 14, 15], [16, 17, 18])):
            path = token_root / f"train/part-{index:05d}.npy"
            np.asarray(values, dtype="<u4").tofile(path)
            shards.append({"path": f"train/{path.name}", "tokens": len(values),
                           "bytes": path.stat().st_size})
        manifest = {"dtype": "<u4", "splits": {"train": {"tokens": 9, "shards": shards}}}
        (token_root / "manifest.json").write_text(json.dumps(manifest))
        return token_root

    def test_dataset_reads_examples_across_shards_and_batches_them(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as directory:
            root = self.make_data(Path(directory))
            dataset = ShardedTokenDataset(root, "train", sequence_length=4)
            self.assertEqual(len(dataset), 2)
            self.assertEqual(dataset[0]["input_ids"].tolist(), [10, 11, 12, 13])
            self.assertEqual(dataset[0]["labels"].tolist(), [11, 12, 13, 14])
            self.assertEqual(dataset[1]["input_ids"].tolist(), [14, 15, 16, 17])
            self.assertEqual(dataset[1]["labels"].tolist(), [15, 16, 17, 18])
            batch = next(iter(build_dataloader(
                root, "train", sequence_length=4, batch_size=2, shuffle=False
            )))
            self.assertEqual(tuple(batch["input_ids"].shape), (2, 4))
            self.assertEqual(batch["input_ids"].dtype, torch.int64)

    def test_model_is_causal_and_can_optimize_one_batch(self):
        torch.manual_seed(1)
        config = ModelConfig(vocab_size=32, dim=16, num_heads=4, num_layers=1,
                             mlp_hidden_size=32, max_sequence_length=6,
                             tie_embeddings=True)
        model = TinyDecoderLM(config)
        model.eval()
        left = torch.tensor([[1, 2, 3, 4, 5, 6]])
        right = torch.tensor([[1, 2, 3, 9, 10, 11]])
        with torch.no_grad():
            left_logits = model(left)
            right_logits = model(right)
        # Later tokens cannot alter logits at earlier causal positions.
        torch.testing.assert_close(left_logits[:, :3], right_logits[:, :3])
        self.assertIs(model.lm_head.weight, model.token_embedding.weight)

        model.train()
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        labels = torch.tensor([[2, 3, 4, 5, 6, 7]])
        before = model.loss(left, labels)
        before.backward()
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        after = model.loss(left, labels)
        self.assertTrue(torch.isfinite(after))
        self.assertNotEqual(before.item(), after.item())

    def test_gqa_moe_and_all_loss_terms_run_on_one_rank(self):
        config = ModelConfig(
            vocab_size=32, dim=16, num_heads=4, num_kv_heads=2,
            num_layers=2, mlp_hidden_size=32, max_sequence_length=6,
            moe_num_experts=2, moe_top_k=2,
        )
        model = TinyDecoderLM(config)
        inputs = torch.tensor([[1, 2, 3, 4, 5, 6]])
        labels = torch.tensor([[2, 3, 4, 5, 6, 7]])
        losses = model.compute_loss(inputs, labels)
        self.assertEqual(set(losses), {
            "loss", "cross_entropy", "z_loss", "load_balance_loss"
        })
        self.assertTrue(all(torch.isfinite(value) for value in losses.values()))
        losses["loss"].backward()

    def test_sampler_and_cosine_schedule_are_resumable_and_bounded(self):
        dataset = list(range(12))
        sampler = StatefulDistributedSampler(dataset, rank=1, world_size=2,
                                             shuffle=False)
        iterator = iter(sampler)
        self.assertEqual(next(iterator), 1)
        state = sampler.state_dict()
        restored = StatefulDistributedSampler(dataset, rank=1, world_size=2,
                                              shuffle=False)
        restored.load_state_dict(state)
        self.assertEqual(list(restored), [3, 5, 7, 9, 11])
        parameter = torch.nn.Parameter(torch.zeros(()))
        optimizer = torch.optim.AdamW([parameter], lr=1.0)
        config = OptimizerConfig(learning_rate=1.0, warmup_steps=2,
                                 final_lr_ratio=0.1)
        schedule = CosineWithWarmup(optimizer, config, total_steps=10)
        self.assertEqual(schedule.value(1), 0.5)
        self.assertAlmostEqual(schedule.value(10), 0.1)


if __name__ == "__main__":
    unittest.main()
