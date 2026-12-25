import os
import torch
from vllm import _custom_ops as vllm_ops
from . import _C  # noqa: F401

_BF16_GEMV_MAX_M = int(os.environ.get("SPARK_SM121_BF16_GEMV_MAX_M", "16"))


@torch.library.custom_op("spark_sm121::fp8_linear", mutates_args=())
def fp8_linear(
    x: torch.Tensor,
    w_fp8: torch.Tensor,
    weight_scale: torch.Tensor,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    orig_shape = x.shape
    k = orig_shape[-1]
    n = w_fp8.shape[0]
    x2d = x.reshape(-1, k).contiguous()
    m = x2d.shape[0]
    if m == 0:
        return x.new_empty((*orig_shape[:-1], n))
    max_m = 4 if n >= 32768 else (8 if n * k >= 20_000_000 else 16)
    if m <= max_m and (k % 16 == 0) and w_fp8.is_contiguous():
        out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
        _C.fp8_w8a16_gemv(x2d, w_fp8, weight_scale, out, 1)
        if bias is not None:
            out = out + bias
    else:
        xq, xs = vllm_ops.scaled_fp8_quant(x2d, use_per_token_if_dynamic=True)
        out = torch._scaled_mm(
            xq,
            w_fp8.t(),
            scale_a=xs,
            scale_b=weight_scale.view(1, n),
            bias=bias,
            out_dtype=torch.bfloat16,
        )
    return out.reshape(*orig_shape[:-1], n)


@fp8_linear.register_fake
def _fp8_linear_fake(
    x: torch.Tensor,
    w_fp8: torch.Tensor,
    weight_scale: torch.Tensor,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    return x.new_empty((*x.shape[:-1], w_fp8.shape[0]))


@torch.library.custom_op("spark_sm121::bf16_linear_fp32", mutates_args=())
def bf16_linear_fp32(x: torch.Tensor, w_bf16: torch.Tensor) -> torch.Tensor:
    orig_shape = x.shape
    k = orig_shape[-1]
    n = w_bf16.shape[0]
    x2d = x.reshape(-1, k).contiguous()
    m = x2d.shape[0]
    if m == 0:
        return x.new_empty((*orig_shape[:-1], n), dtype=torch.float32)
    if m <= _BF16_GEMV_MAX_M and (k % 8 == 0) and w_bf16.is_contiguous():
        out = torch.empty((m, n), dtype=torch.float32, device=x.device)
        _C.bf16_gemv(x2d, w_bf16, out, None)
    else:
        out = torch.mm(x2d, w_bf16.t(), out_dtype=torch.float32)
    return out.reshape(*orig_shape[:-1], n)


@bf16_linear_fp32.register_fake
def _bf16_linear_fp32_fake(x: torch.Tensor, w_bf16: torch.Tensor) -> torch.Tensor:
    return x.new_empty((*x.shape[:-1], w_bf16.shape[0]), dtype=torch.float32)


@torch.library.custom_op("spark_sm121::bf16_linear_bf16", mutates_args=())
def bf16_linear_bf16(x: torch.Tensor, w_bf16: torch.Tensor) -> torch.Tensor:
    orig_shape = x.shape
    k = orig_shape[-1]
    n = w_bf16.shape[0]
    x2d = x.reshape(-1, k).contiguous()
    m = x2d.shape[0]
    if m == 0:
        return x.new_empty((*orig_shape[:-1], n), dtype=torch.bfloat16)
    if m <= _BF16_GEMV_MAX_M and (k % 8 == 0) and w_bf16.is_contiguous():
        scratch = torch.empty((m, n), dtype=torch.float32, device=x.device)
        out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
        _C.bf16_gemv(x2d, w_bf16, scratch, out)
    else:
        out = torch.mm(x2d, w_bf16.t())
    return out.reshape(*orig_shape[:-1], n)


@bf16_linear_bf16.register_fake
def _bf16_linear_bf16_fake(x: torch.Tensor, w_bf16: torch.Tensor) -> torch.Tensor:
    return x.new_empty((*x.shape[:-1], w_bf16.shape[0]), dtype=torch.bfloat16)


@torch.library.custom_op("spark_sm121::wide_read_rms_norm", mutates_args=())
def wide_read_rms_norm(
    streams: torch.Tensor,
    update: torch.Tensor | None,
    extra_update: torch.Tensor | None,
    write_logit: torch.Tensor | None,
    retention_logit: torch.Tensor | None,
    max_forget: float,
    read_logit: torch.Tensor,
    weight1: torch.Tensor,
    eps1: float,
    store_normed1: bool,
    read_logit2: torch.Tensor | None,
    weight2: torch.Tensor | None,
    eps2: float,
    store_normed2: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    m = streams.shape[0]
    h = weight1.shape[0]
    read2 = read_logit2 is not None and weight2 is not None
    write = update is not None and write_logit is not None and retention_logit is not None
    new_streams = (
        torch.empty_like(streams, memory_format=torch.contiguous_format)
        if write
        else streams.new_empty((0,))
    )
    out1 = streams.new_empty((m, h) if store_normed1 else (0,), dtype=weight1.dtype)
    out2 = streams.new_empty(
        (m, h) if (read2 and store_normed2) else (0,),
        dtype=weight2.dtype if weight2 is not None else weight1.dtype,
    )
    if m > 0:
        _C.wide_read_rms_norm(
            streams,
            update,
            extra_update,
            write_logit,
            retention_logit,
            max_forget,
            read_logit,
            weight1,
            out1,
            eps1,
            store_normed1,
            read_logit2,
            weight2,
            out2,
            eps2,
            store_normed2,
            new_streams,
        )
    return new_streams, out1, out2


@wide_read_rms_norm.register_fake
def _wide_read_rms_norm_fake(
    streams: torch.Tensor,
    update: torch.Tensor | None,
    extra_update: torch.Tensor | None,
    write_logit: torch.Tensor | None,
    retention_logit: torch.Tensor | None,
    max_forget: float,
    read_logit: torch.Tensor,
    weight1: torch.Tensor,
    eps1: float,
    store_normed1: bool,
    read_logit2: torch.Tensor | None,
    weight2: torch.Tensor | None,
    eps2: float,
    store_normed2: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    m = streams.shape[0]
    h = weight1.shape[0]
    read2 = read_logit2 is not None and weight2 is not None
    write = update is not None and write_logit is not None and retention_logit is not None
    new_streams = (
        torch.empty_like(streams, memory_format=torch.contiguous_format)
        if write
        else streams.new_empty((0,))
    )
    out1 = streams.new_empty((m, h) if store_normed1 else (0,), dtype=weight1.dtype)
    out2 = streams.new_empty(
        (m, h) if (read2 and store_normed2) else (0,),
        dtype=weight2.dtype if weight2 is not None else weight1.dtype,
    )
    return new_streams, out1, out2


@torch.library.custom_op("spark_sm121::bounded_radix_topk", mutates_args={"output"})
def bounded_radix_topk(
    logits: torch.Tensor,
    lengths: torch.Tensor,
    output: torch.Tensor,
    topk: int,
    max_seq_len: int,
) -> None:
    _C.bounded_radix_topk(logits, lengths, output, topk, max_seq_len)


@bounded_radix_topk.register_fake
def _bounded_radix_topk_fake(
    logits: torch.Tensor,
    lengths: torch.Tensor,
    output: torch.Tensor,
    topk: int,
    max_seq_len: int,
) -> None:
    return None
