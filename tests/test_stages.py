"""Numerical and state-transition checks for the three-stage learning pipeline."""

import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest
import subprocess

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from config import ModelConfig, TrainConfig
from distributed import DistributedContext
from model import TinyDecoderLM, yarn_frequencies
from optimizer import LearningRateSchedule
from pretrain_data import DocumentTokenDataset
from precision import configure_precision, autocast_context, linear
from pretrain_stages import stage_configs
from trainer import Trainer, build_loaders


def make_data(root):
    root.mkdir(parents=True, exist_ok=True)
    manifest = {"dtype": "<u4", "vocab_size": 32, "pad_token_id": 0, "splits": {}}
    for split in ("train", "validation"):
        (root / split).mkdir()
        values = np.array([1, 2, 3, 31, 4, 5, 31, 6, 7, 8, 9, 31], dtype="<u4")
        shards = []
        for index, tokens in enumerate((values[:5], values[5:])):
            relative = f"{split}/{index}.npy"
            tokens.tofile(root / relative)
            shards.append({"path": relative, "tokens": len(tokens)})
        manifest["splits"][split] = {"tokens": len(values), "shards": shards}
        docs = [{"start": a, "end": b} for a, b in ((0, 4), (4, 7), (7, 12))]
        (root / split / "documents.jsonl").write_text(
            "".join(json.dumps(doc) + "\n" for doc in docs))
    (root / "manifest.json").write_text(json.dumps(manifest))


def tiny_config(root, name="stage1", length=4):
    config = TrainConfig.from_dict({
        "steps": 2, "batch_size": 2, "microbatch_size": 1,
        "sequence_length": length, "device": "cpu", "eval_every": 2,
        "eval_batches": 1, "checkpoint_every": 2, "stage_name": name,
        "output_dir": str(root / name), "data_root": str(root / "data"),
        "model": {"vocab_size": 32, "dim": 16, "num_heads": 2, "mlp_hidden_size": 32},
        "optimizer": {"warmup_steps": 0},
        "mixed_precision": {"param_dtype": "bfloat16"},
    })
    config.validate()
    return config


def make_trainer(config):
    ctx = DistributedContext(config.parallel, torch.device("cpu"))
    model = TinyDecoderLM(config.model)
    configure_precision(model, config, ctx.device)
    return Trainer(config, ctx, model, *build_loaders(config, ctx))


class StageTests(unittest.TestCase):
    def test_yarn_identity_and_olmo_ramp(self):
        base = ModelConfig(dim=128, num_heads=2)
        original, scale = yarn_frequencies(base, 64)
        self.assertEqual(scale, 1)
        base.yarn_factor = 8
        scaled, scale = yarn_frequencies(base, 64)
        self.assertGreater(scale, 1)
        self.assertTrue(torch.all(scaled <= original))
        self.assertTrue(torch.all(scaled >= original / 8))
        torch.testing.assert_close(scaled[0], original[0])
        torch.testing.assert_close(scaled[-1], original[-1] / 8)

    def test_fp8_quantizes_forward_and_backward_with_fp32_parameters(self):
        torch.manual_seed(17)
        x = torch.randn(3, 7, requires_grad=True)
        weight = torch.randn(11, 7, requires_grad=True)
        output = linear(x, weight, backend="emulated")
        reference = x @ weight.t()
        self.assertFalse(torch.equal(output, reference))
        torch.testing.assert_close(output, reference, rtol=0.15, atol=0.15)
        output.square().mean().backward()
        self.assertTrue(torch.isfinite(x.grad).all())
        self.assertTrue(torch.isfinite(weight.grad).all())
        self.assertEqual(weight.grad.dtype, torch.float32)

    def test_native_fp8_rejects_cpu_instead_of_silent_fallback(self):
        config = TrainConfig()
        config.mixed_precision.param_dtype = "bfloat16"
        config.mixed_precision.fp8_enabled = True
        with self.assertRaisesRegex(ValueError, "Native FP8"):
            configure_precision(TinyDecoderLM(ModelConfig(vocab_size=32)), config,
                                torch.device("cpu"))

    def test_moe_bf16_fp8_dispatch_keeps_compatible_dtypes(self):
        config = TrainConfig()
        config.mixed_precision.param_dtype = "bfloat16"
        config.mixed_precision.fp8_enabled = True
        config.mixed_precision.fp8_backend = "emulated"
        model = TinyDecoderLM(ModelConfig(vocab_size=32, dim=16, num_heads=2,
                              mlp_hidden_size=32, max_sequence_length=4,
                              moe_num_experts=2, moe_top_k=2))
        configure_precision(model, config, torch.device("cpu"))
        tokens = torch.tensor([[1, 2, 3, 4]])
        with autocast_context(config, torch.device("cpu")):
            loss = model(tokens, tokens)["loss"]
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(all(p.grad is None or torch.isfinite(p.grad).all()
                            for p in model.parameters()))

    def test_activation_checkpoint_modes_preserve_gradients(self):
        config = ModelConfig(vocab_size=32, dim=16, num_heads=2,
                             mlp_hidden_size=32, max_sequence_length=4)
        reference = TinyDecoderLM(config)
        tokens = torch.tensor([[1, 2, 3, 4]])
        reference(tokens, tokens)["loss"].backward()
        for mode in ("full", "feed_forward"):
            model = TinyDecoderLM(config, activation_checkpointing=mode)
            model.load_state_dict(reference.state_dict())
            model(tokens, tokens)["loss"].backward()
            for actual, expected in zip(model.parameters(), reference.parameters()):
                torch.testing.assert_close(actual.grad, expected.grad)

    def test_packing_preserves_tokens_and_masks_cross_document_targets(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            make_data(root / "data")
            ds = DocumentTokenDataset(root / "data", sequence_length=5, packing=True)
            inputs, targets = [], []
            for item in ds:
                valid = item["document_ids"] >= 0
                inputs.extend(item["input_ids"][valid].tolist())
                targets.extend(item["labels"][item["labels"] != -100].tolist())
                self.assertTrue((item["labels"][~valid] == -100).all())
                self.assertTrue((item["labels"][item["input_ids"] == 31] == -100).all())
            self.assertEqual(sorted(inputs), sorted([1, 2, 3, 31, 4, 5, 31, 6, 7, 8, 9, 31]))
            self.assertEqual(sorted(targets), sorted([2, 3, 31, 5, 31, 7, 8, 9, 31]))

    def test_document_attention_isolation_and_all_masked_loss(self):
        config = ModelConfig(vocab_size=32, dim=16, num_heads=2,
                             mlp_hidden_size=32, max_sequence_length=6)
        model = TinyDecoderLM(config)
        docs = torch.tensor([[0, 0, 0, 1, 1, 1]])
        a = model(torch.tensor([[1, 2, 3, 4, 5, 6]]), document_ids=docs)
        b = model(torch.tensor([[7, 8, 9, 4, 5, 6]]), document_ids=docs)
        torch.testing.assert_close(a[:, 3:], b[:, 3:])
        losses = model(torch.ones((1, 6), dtype=torch.long),
                       torch.full((1, 6), -100), document_ids=docs)
        self.assertEqual(float(losses["loss"].detach()), 0)
        losses["loss"].backward()

    def test_three_stages_and_resume_preserve_the_right_state(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            make_data(root / "data")
            first_config = tiny_config(root)
            first = make_trainer(first_config)
            first.fit()
            self.assertEqual(first.step, 2)
            first_weights = copy.deepcopy(first.model.state_dict())
            first_moments = copy.deepcopy(first.optimizer.state_dict()["state"])
            for state in first_moments.values():
                self.assertEqual(state["exp_avg"].dtype, torch.float32)

            second_config = tiny_config(root, "stage2")
            second_config.init_checkpoint = str(root / "stage1")
            second_config.optimizer.learning_rate = 0.0002
            second_config.optimizer.schedule = "linear"
            second = make_trainer(second_config)
            second.maybe_resume()
            self.assertEqual((second.step, second.tokens_seen), (0, 0))
            self.assertEqual(second.train_loader.sampler.offset, 0)
            self.assertEqual(second.optimizer.param_groups[0]["lr"], 0.0002)
            for key, value in first_weights.items():
                torch.testing.assert_close(second.model.state_dict()[key], value)
            for key, state in second.optimizer.state_dict()["state"].items():
                torch.testing.assert_close(state["exp_avg"], first_moments[key]["exp_avg"])
            second.fit()

            third_config = tiny_config(root, "stage3", length=8)
            third_config.init_checkpoint = str(root / "stage2")
            third_config.document_packing = third_config.intra_document_masking = True
            third_config.model.yarn_factor = 2
            third_config.model.yarn_original_context_length = 4
            third_config.mixed_precision.fp8_enabled = True
            third_config.mixed_precision.fp8_backend = "emulated"
            third = make_trainer(third_config)
            third.fit()
            self.assertTrue(all(p.dtype == torch.float32 for p in third.model.parameters()))
            restored = make_trainer(third_config)
            restored.maybe_resume()
            self.assertTrue(restored.resumed)
            self.assertEqual(restored.step, third.step)
            self.assertEqual(restored.train_loader.sampler.state_dict(),
                             third.train_loader.sampler.state_dict())
            for p, q in zip(third.model.parameters(), restored.model.parameters()):
                torch.testing.assert_close(p, q)
            # A completed stage must also be a safe no-op when rerun.
            self.assertEqual(restored.fit()["step"], 2)

    def test_linear_schedule_and_stage_recipe(self):
        config = tiny_config(Path("/tmp"))
        config.optimizer.schedule = "linear"
        config.optimizer.learning_rate = 1
        config.optimizer.final_lr_ratio = 0
        config.optimizer.warmup_steps = 2
        opt = torch.optim.AdamW([torch.nn.Parameter(torch.ones(1))])
        schedule = LearningRateSchedule(opt, config.optimizer, 10)
        self.assertEqual(schedule.value(1), 0.5)
        self.assertEqual(schedule.value(6), 0.5)
        self.assertEqual(schedule.value(10), 0)
        configs = list(stage_configs(json.loads((ROOT / "configs/three_stage.json").read_text())))
        self.assertEqual(len(configs), 3)
        self.assertEqual(configs[1].init_checkpoint, configs[0].output_dir)
        self.assertTrue(configs[2].mixed_precision.fp8_enabled)

    def test_cli_runner_executes_three_stages_and_reruns_completed_stages(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as temp:
            root = Path(temp)
            make_data(root / "data")
            shared = tiny_config(root).to_dict()
            stages = [
                {"stage_name": "first", "output_dir": str(root / "first")},
                {"stage_name": "second", "output_dir": str(root / "second"),
                 "optimizer": {"schedule": "linear", "warmup_steps": 0}},
                {"stage_name": "third", "output_dir": str(root / "third"),
                 "sequence_length": 8, "model": {"yarn_factor": 2,
                                                "yarn_original_context_length": 4},
                 "document_packing": True, "intra_document_masking": True,
                 "mixed_precision": {"fp8_enabled": True, "fp8_backend": "emulated"}},
            ]
            recipe = root / "recipe.json"
            recipe.write_text(json.dumps({"shared": shared, "stages": stages}))
            command = [sys.executable, str(ROOT / "scripts/pretrain_stages.py"),
                       "--config", str(recipe)]
            for _ in range(2):
                result = subprocess.run(command, capture_output=True, text=True, timeout=60)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            for stage in stages:
                run = Path(stage["output_dir"])
                self.assertTrue((run / "checkpoints/latest.json").is_file())
                metrics = [json.loads(line) for line in (run / "metrics.jsonl").read_text().splitlines()]
                self.assertEqual(metrics[-1]["step"], 2)
                self.assertEqual(metrics[-1]["stage"], stage["stage_name"])

    @unittest.skipUnless(torch.cuda.is_available(), "Native FP8 requires CUDA hardware")
    def test_native_fp8_forward_and_backward(self):
        if torch.cuda.get_device_capability() < (9, 0):
            self.skipTest("Native FP8 requires SM90+")
        torch.manual_seed(7)
        x = torch.randn(17, 31, device="cuda", requires_grad=True)
        weight = torch.randn(33, 31, device="cuda", requires_grad=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            output = linear(x, weight, backend="native")
            reference = torch.nn.functional.linear(x, weight)
        torch.testing.assert_close(output, reference, rtol=0.2, atol=0.5)
        output.float().square().mean().backward()
        self.assertTrue(torch.isfinite(x.grad).all())
        self.assertTrue(torch.isfinite(weight.grad).all())


if __name__ == "__main__":
    unittest.main()
