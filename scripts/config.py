"""Typed configuration for the GPT-600 pretraining baseline."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class ModelConfig:
    vocab_size: int = 50_280
    dim: int = 128
    num_heads: int = 4
    num_kv_heads: int | None = None
    num_layers: int = 1
    mlp_hidden_size: int = 352
    max_sequence_length: int = 128
    rope_theta: float = 500_000.0
    yarn_factor: float = 1.0
    yarn_original_context_length: int = 8192
    yarn_beta_fast: float = 32.0
    yarn_beta_slow: float = 1.0
    rms_norm_eps: float = 1e-6
    qk_norm: bool = True
    reordered_norm: bool = True
    tie_embeddings: bool = False
    moe_num_experts: int = 0
    moe_top_k: int = 1
    moe_frequency: int = 1
    moe_aux_loss_multiplier: float = 0.01
    z_loss_multiplier: float = 1e-5

    def validate(self) -> None:
        if (self.rope_theta <= 1 or self.yarn_factor < 1 or
                self.yarn_original_context_length < 1 or
                not 0 < self.yarn_beta_slow < self.yarn_beta_fast):
            raise ValueError("Invalid RoPE/YaRN configuration")
        positive = (
            self.vocab_size,
            self.dim,
            self.num_heads,
            self.num_layers,
            self.mlp_hidden_size,
            self.max_sequence_length,
        )
        if min(positive) < 1:
            raise ValueError("All model dimensions must be positive")
        self.num_kv_heads = self.num_heads if self.num_kv_heads is None else self.num_kv_heads
        if self.dim % self.num_heads:
            raise ValueError("dim must be divisible by num_heads")
        if self.num_heads % self.num_kv_heads:
            raise ValueError("num_heads must be divisible by num_kv_heads")
        if (self.dim // self.num_heads) % 2:
            raise ValueError("attention head dimension must be even for RoPE")
        if self.moe_num_experts < 0 or self.moe_top_k < 1:
            raise ValueError("Invalid MoE configuration")
        if self.moe_num_experts and self.moe_top_k > self.moe_num_experts:
            raise ValueError("moe_top_k cannot exceed moe_num_experts")
        if self.moe_frequency < 1:
            raise ValueError("moe_frequency must be positive")


@dataclass
class ParallelConfig:
    data_parallel_size: int = 1
    tensor_parallel_size: int = 1
    context_parallel_size: int = 1
    expert_parallel_size: int = 1
    use_fsdp: bool = False
    fsdp_cpu_offload: bool = False

    def validate(self, world_size: int | None = None) -> None:
        sizes = (
            self.data_parallel_size,
            self.tensor_parallel_size,
            self.context_parallel_size,
            self.expert_parallel_size,
        )
        if min(sizes) < 1:
            raise ValueError("Parallel sizes must be positive")
        product = 1
        for size in sizes:
            product *= size
        if world_size is not None and product != world_size:
            raise ValueError(
                f"dp*tp*cp*ep must equal WORLD_SIZE ({product} != {world_size})"
            )
        if self.tensor_parallel_size > 1 and self.expert_parallel_size > 1:
            raise ValueError(
                "This educational baseline supports TP and EP separately; combining them "
                "requires sharding each expert's matrices and is intentionally left explicit"
            )


@dataclass
class OptimizerConfig:
    schedule: str = "cosine"
    learning_rate: float = 6e-4
    weight_decay: float = 0.1
    betas: tuple[float, float] = (0.9, 0.95)
    eps: float = 1e-8
    grad_clip: float = 1.0
    warmup_steps: int = 2_000
    final_lr_ratio: float = 0.1
    skip_step_window: int = 128
    skip_step_sigma: float = 6.0


@dataclass
class PrecisionConfig:
    # None preserves the original `precision` CLI/config option.
    param_dtype: str | None = None
    reduce_dtype: str = "float32"
    fp8_enabled: bool = False
    fp8_backend: str = "native"  # native CUDA GEMMs or numerical CPU/CUDA emulation

    def validate(self, legacy_precision: str) -> None:
        if (self.param_dtype or legacy_precision) not in {"float32", "bfloat16", "float16"}:
            raise ValueError("Unsupported computation dtype")
        if self.reduce_dtype not in {"float32", "bfloat16", "float16"}:
            raise ValueError("Unsupported gradient reduction dtype")
        if self.fp8_backend not in {"native", "emulated"}:
            raise ValueError("fp8_backend must be native or emulated")
        if self.fp8_enabled and self.fp8_backend == "native" and (
                self.param_dtype or legacy_precision) != "bfloat16":
            raise ValueError("Native FP8 requires BF16 computation in this baseline")


@dataclass
class TrainConfig:
    steps: int = 20
    token_budget: int | None = None
    batch_size: int = 2
    microbatch_size: int = 1
    sequence_length: int = 128
    seed: int = 42
    device: str = "auto"
    precision: str = "float32"
    mixed_precision: PrecisionConfig = field(default_factory=PrecisionConfig)
    stage_name: str = "pretrain"
    init_checkpoint: str | None = None
    load_optimizer_state: bool = True
    document_packing: bool = False
    intra_document_masking: bool = False
    compile_model: bool = False
    activation_checkpointing: bool | str = False
    eval_every: int = 10
    eval_batches: int = 4
    log_every: int = 1
    checkpoint_every: int = 10
    keep_checkpoints: int = 3
    resume: bool = True
    output_dir: str = "runs/baseline_pretrain"
    data_root: str = "data/tokenized"
    model: ModelConfig = field(default_factory=ModelConfig)
    parallel: ParallelConfig = field(default_factory=ParallelConfig)
    optimizer: OptimizerConfig = field(default_factory=OptimizerConfig)

    def validate(self, world_size: int | None = None) -> None:
        values = (
            self.steps,
            self.batch_size,
            self.microbatch_size,
            self.sequence_length,
            self.eval_batches,
            self.log_every,
            self.checkpoint_every,
        )
        if min(values) < 1:
            raise ValueError("Training counts must be positive")
        if self.batch_size % self.microbatch_size:
            raise ValueError("batch_size must be divisible by microbatch_size")
        if self.precision not in {"float32", "bfloat16", "float16"}:
            raise ValueError("precision must be float32, bfloat16, or float16")
        self.mixed_precision.validate(self.precision)
        if self.activation_checkpointing not in {False, True, "full", "feed_forward"}:
            raise ValueError("activation_checkpointing must be false, true/full, or feed_forward")
        if self.optimizer.schedule not in {"cosine", "linear", "constant"}:
            raise ValueError("schedule must be cosine, linear, or constant")
        if (self.optimizer.warmup_steps < 0 or
                not 0 <= self.optimizer.final_lr_ratio <= 1 or self.keep_checkpoints < 1):
            raise ValueError("Invalid schedule or checkpoint retention")
        if self.token_budget is not None and self.token_budget < 1:
            raise ValueError("token_budget must be positive")
        if self.eval_every < 1:
            raise ValueError("eval_every must be positive")
        self.model.max_sequence_length = self.sequence_length
        self.model.validate()
        self.parallel.validate(world_size)
        if self.sequence_length % self.parallel.context_parallel_size:
            raise ValueError("sequence_length must be divisible by context_parallel_size")
        if self.model.num_heads % self.parallel.tensor_parallel_size:
            raise ValueError("num_heads must be divisible by tensor_parallel_size")
        if self.model.num_kv_heads % self.parallel.tensor_parallel_size:
            raise ValueError("num_kv_heads must be divisible by tensor_parallel_size")
        if self.model.mlp_hidden_size % self.parallel.tensor_parallel_size:
            raise ValueError("mlp_hidden_size must be divisible by tensor_parallel_size")
        if self.parallel.expert_parallel_size > 1:
            if not self.model.moe_num_experts:
                raise ValueError("expert parallelism requires moe_num_experts > 0")
            if self.model.moe_num_experts % self.parallel.expert_parallel_size:
                raise ValueError("moe_num_experts must be divisible by expert_parallel_size")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "TrainConfig":
        raw = dict(raw)
        raw["model"] = ModelConfig(**raw.get("model", {}))
        raw["parallel"] = ParallelConfig(**raw.get("parallel", {}))
        raw["mixed_precision"] = PrecisionConfig(**raw.get("mixed_precision", {}))
        opt = dict(raw.get("optimizer", {}))
        if "betas" in opt:
            opt["betas"] = tuple(opt["betas"])
        raw["optimizer"] = OptimizerConfig(**opt)
        return cls(**raw)


def resolve_paths(config: TrainConfig, root: Path) -> TrainConfig:
    """Resolve user-facing relative paths against the GPT-600 directory."""
    for name in ("output_dir", "data_root", "init_checkpoint"):
        if getattr(config, name) is None:
            continue
        path = Path(getattr(config, name))
        if not path.is_absolute():
            setattr(config, name, str(root / path))
    return config
