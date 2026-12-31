"""FP32 persistent weights, autocast computation, and scaled FP8 linear GEMMs.

The emulated backend rounds operands to real FP8 formats, then multiplies their
dequantized FP32 values. It teaches quantization error, not hardware speed.
The native backend uses CUDA scaled GEMMs; it never silently falls back.
"""

from contextlib import nullcontext

import torch
import torch.nn.functional as F


def compute_dtype(config):
    return getattr(torch, config.mixed_precision.param_dtype or config.precision)


def autocast_context(config, device):
    dtype = compute_dtype(config)
    if dtype == torch.float32:
        return nullcontext()
    if device.type not in {"cpu", "cuda"}:
        raise ValueError("Mixed precision requires CPU or CUDA; choose float32 on MPS")
    if device.type == "cuda" and dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
        raise ValueError("This CUDA device does not support BF16")
    return torch.autocast(device_type=device.type, dtype=dtype)


def configure_precision(model, config, device):
    policy = config.mixed_precision
    model.float()  # Persistent/master parameters and AdamW moments remain FP32.
    autocast_context(config, device)  # Validate instead of silently ignoring policy.
    if not policy.fp8_enabled:
        return
    if policy.fp8_backend == "native":
        if (device.type != "cuda" or torch.cuda.get_device_capability(device) < (9, 0)
                or not hasattr(torch, "_scaled_mm")):
            raise ValueError("Native FP8 needs a supported CUDA GPU (SM90+) and torch._scaled_mm; "
                             "use fp8_backend=emulated for CPU learning")
    # Custom TP layers keep their original Parameters and collective semantics.
    from parallel import ColumnParallelLinear, RowParallelLinear
    for module in model.modules():
        if isinstance(module, (ColumnParallelLinear, RowParallelLinear)):
            module.fp8_backend = policy.fp8_backend
    # Embeddings, router, norms, attention kernels and vocabulary head stay outside FP8.


def _quantize(value, dtype):
    value = value.float()
    limit = torch.finfo(dtype).max
    # Return the dequantization multiplier expected by scaled_mm.
    scale = value.abs().amax().clamp(min=1e-12) / limit
    return (value / scale).clamp(-limit, limit).to(dtype), scale.reshape(())


def _gemm(a, b, backend, *, grad=False, out_dtype=torch.float32):
    """a[M,K] @ b[K,N], padding GEMM dimensions to Tensor Core multiples."""
    m, k, n = a.shape[0], a.shape[1], b.shape[1]
    if min(m, k, n) == 0:
        return a.new_zeros((m, n), dtype=out_dtype)
    pad = lambda size: (-size) % 16
    a = F.pad(a.float(), (0, pad(k), 0, pad(m)))
    b = F.pad(b.float(), (0, pad(n), 0, pad(k)))
    qa, sa = _quantize(a, torch.float8_e5m2 if grad else torch.float8_e4m3fn)
    qb, sb = _quantize(b, torch.float8_e4m3fn)
    # Disable surrounding autocast so emulation actually accumulates in FP32.
    with torch.autocast(device_type=a.device.type, enabled=False):
        if backend == "emulated":
            output = (qa.float() * sa) @ (qb.float() * sb)
        else:
            output = torch._scaled_mm(
                qa.contiguous(), qb.t().contiguous().t(), scale_a=sa, scale_b=sb,
                out_dtype=torch.bfloat16, use_fast_accum=False,
            )
    return output[:m, :n].to(out_dtype)


class _FP8Linear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, inputs, weight, bias, backend, output_dtype):
        ctx.save_for_backward(inputs, weight)
        ctx.backend, ctx.has_bias = backend, bias is not None
        flat = inputs.reshape(-1, inputs.shape[-1])
        output = _gemm(flat, weight.t(), backend, out_dtype=output_dtype)
        if bias is not None:
            output = output + bias.to(output_dtype)
        return output.reshape(*inputs.shape[:-1], weight.shape[0])

    @staticmethod
    def backward(ctx, gradient):
        inputs, weight = ctx.saved_tensors
        grad = gradient.reshape(-1, gradient.shape[-1])
        flat = inputs.reshape(-1, inputs.shape[-1])
        dx = _gemm(grad, weight, ctx.backend, grad=True, out_dtype=inputs.dtype)
        dw = _gemm(grad.t(), flat, ctx.backend, grad=True, out_dtype=weight.dtype)
        db = grad.float().sum(0).to(weight.dtype) if ctx.has_bias else None
        return dx.reshape_as(inputs), dw, db, None, None


def linear(inputs, weight, bias=None, backend=None):
    if backend is None:
        return F.linear(inputs, weight, bias)
    device_type = inputs.device.type
    dtype = (torch.get_autocast_dtype(device_type)
             if torch.is_autocast_enabled(device_type) else inputs.dtype)
    return _FP8Linear.apply(inputs, weight, bias, backend, dtype)
