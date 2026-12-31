"""Two-process CPU smoke test for GPT-600 model-parallel collectives.

Run directly; it is intentionally separate from fast unit-test discovery:
    python tests/distributed_smoke.py tensor
    python tests/distributed_smoke.py context
    python tests/distributed_smoke.py expert
"""

from pathlib import Path
import os
import sys
import tempfile

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from config import ModelConfig, ParallelConfig, TrainConfig
from precision import configure_precision, autocast_context
from distributed import DistributedContext, synchronize_model_parameters
from model import TinyDecoderLM


def worker(rank, path, mode, precision_check=False):
    dist.init_process_group("gloo", init_method=f"file://{path}", rank=rank, world_size=2)
    sizes = {"data_parallel_size": 1, "tensor_parallel_size": 1,
             "context_parallel_size": 1, "expert_parallel_size": 1}
    sizes[f"{mode}_parallel_size"] = 2
    parallel = ParallelConfig(**sizes)
    context = DistributedContext(parallel, torch.device("cpu"))
    torch.manual_seed(123 + rank)
    model_config = ModelConfig(vocab_size=64, dim=32, num_heads=4, num_kv_heads=4,
                               num_layers=1, mlp_hidden_size=64,
                               max_sequence_length=8,
                               moe_num_experts=2 if mode == "expert" else 0)
    model = TinyDecoderLM(model_config, tensor_group=context.group("tensor"),
                          context_group=context.group("context"),
                          expert_group=context.group("expert"))
    policy = TrainConfig()
    if precision_check:
        policy.mixed_precision.param_dtype = "bfloat16"
        policy.mixed_precision.fp8_enabled = True
        policy.mixed_precision.fp8_backend = "emulated"
    configure_precision(model, policy, context.device)
    synchronize_model_parameters(model, context)
    torch.manual_seed(900 + (rank if mode == "expert" else 0))
    inputs = torch.randint(0, 64, (2, 8)); labels = torch.randint(0, 64, (2, 8))
    if mode == "context":
        inputs = inputs.chunk(2, dim=1)[rank].contiguous()
        labels = labels.chunk(2, dim=1)[rank].contiguous()
    documents = torch.tensor([[0, 0, 0, 0, 1, 1, 1, 1]]).expand(2, -1)
    with autocast_context(policy, context.device):
        losses = model(inputs, labels,
                       position_offset=rank * inputs.shape[1] if mode == "context" else 0,
                       document_ids=documents if precision_check else None)
    losses["loss"].backward()
    assert torch.isfinite(losses["loss"])
    assert all(parameter.grad is None or torch.isfinite(parameter.grad).all()
               for parameter in model.parameters())
    context.close()


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "tensor"
    if mode not in {"tensor", "context", "expert"}:
        raise SystemExit("mode must be tensor, context, or expert")
    with tempfile.TemporaryDirectory() as directory:
        mp.spawn(worker, args=(str(Path(directory) / "init"), mode, "--precision-check" in sys.argv), nprocs=2, join=True)
