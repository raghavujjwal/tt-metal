# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Constant mask tiles for the Qwen3.8 Gated DeltaNet.

The primitives the delta rule needs that ttml was missing -- ``cumsum``,
``l2_norm``, ``softplus``, ``sum_over_dim``, ``transpose`` and
``shift_along_dim`` -- are now first-class ttml ops in ``ttml::ops`` (see
``sources/ttml/ops/unary_ops.{hpp,cpp}``) with C++ backwards, exposed as
``ttml.ops.unary.*``.  Nothing in this module is an op any more.

What is left here is *data*: the constant triangular tiles the delta rule
multiplies by.  ``masked_fill`` with a constant mask needs no op of its own --
it is a multiply by a 0/1 tensor -- so these are plain tensors, memoized
because the delta rule would otherwise rebuild them once per layer.

The generic slice/concat/split wrappers are shared with the DeepSeek model
rather than duplicated; they are re-exported below.
"""

from __future__ import annotations

import numpy as np

import ttnn
import ttml

# Model-agnostic ttnn autograd wrappers (ttnn's slice/concat/split have no ttml
# backward, and ttml.ops.matmul.matmul_op rejects batched b in backward).
class Slice(ttml.autograd.Function):
    """Autograd-aware slice (ttnn.slice has no backward)."""

    @staticmethod
    def forward(ctx, input, start, end):
        ctx.input_shape = list(input.get_value().shape)
        ctx.start = start
        ctx.end = end
        return ttnn.slice(input.get_value(), start, end)

    @staticmethod
    def backward(ctx, grad_output):
        input_shape = ctx.input_shape
        start = ctx.start
        end = ctx.end
        device = grad_output.device()

        result = grad_output
        for dim in range(len(input_shape)):
            before = start[dim]
            after = input_shape[dim] - end[dim]
            if before == 0 and after == 0:
                continue

            cur_shape = list(result.shape)
            parts = []

            if before > 0:
                z_shape = list(cur_shape)
                z_shape[dim] = before
                parts.append(ttnn.zeros(z_shape, dtype=result.dtype, layout=result.layout, device=device))

            parts.append(result)

            if after > 0:
                z_shape = list(cur_shape)
                z_shape[dim] = after
                parts.append(ttnn.zeros(z_shape, dtype=result.dtype, layout=result.layout, device=device))

            result = ttnn.concat(parts, dim)

        return result


class Concat(ttml.autograd.Function):
    """Autograd-aware concat (ttnn.concat has no backward)."""

    @staticmethod
    def forward(ctx, dim, *tensors):
        ctx.sizes = [list(t.get_value().shape)[dim] for t in tensors]
        ctx.dim = dim
        raw_tensors = [t.get_value() for t in tensors]
        return ttnn.concat(raw_tensors, dim)

    @staticmethod
    def backward(ctx, grad_output):
        dim = ctx.dim
        sizes = ctx.sizes
        shape = list(grad_output.shape)

        grads = []
        offset = 0
        for size in sizes:
            start = [0] * len(shape)
            end = list(shape)
            start[dim] = offset
            end[dim] = offset + size
            grads.append(ttnn.slice(grad_output, start, end))
            offset += size

        return tuple(grads)


class Split(ttml.autograd.Function):
    """Autograd-aware split of one tensor into contiguous chunks along a dim."""

    @staticmethod
    def forward(ctx, input, sizes, dim):
        val = input.get_value()
        rank = len(val.shape)
        if dim < 0:
            dim += rank
        if dim < 0 or dim >= rank:
            raise ValueError(f"autograd_split dim {dim} out of range for rank-{rank} tensor")
        ctx.dim = dim

        axis_size = val.shape[dim]
        if sum(sizes) != axis_size:
            raise ValueError(f"autograd_split sizes {list(sizes)} must tile dim {dim} (size {axis_size})")

        return tuple(ttnn.split(val, list(sizes), dim))

    @staticmethod
    def backward(ctx, *grad_outputs):
        return ttnn.concat(list(grad_outputs), ctx.dim)


class BatchedMatmul(ttml.autograd.Function):
    """Autograd-aware batched matmul supporting batched ``a`` and ``b``."""

    @staticmethod
    def forward(ctx, a, b, transpose_a=False, transpose_b=False):
        a_val = a.get_value()
        b_val = b.get_value()
        ctx.saved = (a_val, b_val, bool(transpose_a), bool(transpose_b))
        return ttnn.matmul(a_val, b_val, transpose_a=bool(transpose_a), transpose_b=bool(transpose_b))

    @staticmethod
    def backward(ctx, grad_output):
        a_val, b_val, transpose_a, transpose_b = ctx.saved
        ctx.saved = None
        if not transpose_a and not transpose_b:
            grad_a = ttnn.matmul(grad_output, b_val, transpose_a=False, transpose_b=True)
            grad_b = ttnn.matmul(a_val, grad_output, transpose_a=True, transpose_b=False)
        elif not transpose_a and transpose_b:
            grad_a = ttnn.matmul(grad_output, b_val, transpose_a=False, transpose_b=False)
            grad_b = ttnn.matmul(grad_output, a_val, transpose_a=True, transpose_b=False)
        elif transpose_a and not transpose_b:
            grad_a = ttnn.matmul(b_val, grad_output, transpose_a=False, transpose_b=True)
            grad_b = ttnn.matmul(a_val, grad_output, transpose_a=False, transpose_b=False)
        else:
            grad_a = ttnn.matmul(b_val, grad_output, transpose_a=True, transpose_b=True)
            grad_b = ttnn.matmul(grad_output, a_val, transpose_a=True, transpose_b=True)
        return grad_a, grad_b


def autograd_slice(tensor, start, end):
    """Slice with autograd backward."""
    return Slice.apply(tensor, start, end)


def autograd_concat(tensors, dim):
    """Concat with autograd backward."""
    return Concat.apply(dim, *tensors)


def autograd_split(tensor, sizes, dim):
    """Split a tensor into contiguous chunks of ``sizes`` along ``dim``."""
    return Split.apply(tensor, sizes, dim)


def autograd_bmm(a, b, transpose_a: bool = False, transpose_b: bool = False):
    """Batched matmul with exact per-batch autograd backward."""
    return BatchedMatmul.apply(a, b, bool(transpose_a), bool(transpose_b))


__all__ = [
    "tril_ones",
    "causal_mask",
    "identity",
    "clear_const_cache",
    "autograd_slice",
    "autograd_concat",
    "autograd_split",
    "autograd_bmm",
]

_CONST_CACHE: dict = {}


def _const_tile(key, build):
    """Memoize a constant device tensor; these are rebuilt every layer otherwise."""
    cached = _CONST_CACHE.get(key)
    if cached is None:
        cached = build()
        _CONST_CACHE[key] = cached
    return cached


def _upload(mask, batch_shape, chunk_size, dtype):
    full = np.broadcast_to(mask, tuple(batch_shape) + (chunk_size, chunk_size)).copy()
    return ttml.autograd.Tensor.from_numpy(full, ttnn.Layout.TILE, dtype)


def tril_ones(chunk_size, batch_shape=(1, 1), *, strict=False, dtype=ttnn.DataType.BFLOAT16):
    """Lower-triangular ones, shaped ``(*batch_shape, C, C)``, memoized.

    ttnn's matmul does not broadcast batch dims (it requires ``BCMK @ BCKN``),
    so constants have to be materialized at the operand's batch shape rather
    than relying on a ``[1, 1, C, C]`` broadcast.

    Args:
        strict: exclude the diagonal (``j < i`` instead of ``j <= i``).
    """
    batch_shape = tuple(int(b) for b in batch_shape)
    key = ("tril", chunk_size, batch_shape, bool(strict), str(dtype))

    def build():
        mask = np.tril(np.ones((chunk_size, chunk_size), dtype=np.float32), k=-1 if strict else 0)
        return _upload(mask, batch_shape, chunk_size, dtype)

    return _const_tile(key, build)


def causal_mask(chunk_size, batch_shape=(1, 1), *, diagonal=0, dtype=ttnn.DataType.BFLOAT16):
    """0/1 keep-mask, shaped ``(*batch_shape, C, C)``, memoized.

    ``diagonal=0`` keeps strictly below the diagonal (the reference's
    ``masked_fill(triu(diagonal=0), 0)``); ``diagonal=1`` keeps the diagonal too
    (``masked_fill(triu(diagonal=1), 0)``).
    """
    batch_shape = tuple(int(b) for b in batch_shape)
    key = ("keep", chunk_size, batch_shape, diagonal, str(dtype))

    def build():
        mask = np.tril(np.ones((chunk_size, chunk_size), dtype=np.float32), k=diagonal - 1)
        return _upload(mask, batch_shape, chunk_size, dtype)

    return _const_tile(key, build)


def identity(chunk_size, batch_shape=(1, 1), dtype=ttnn.DataType.BFLOAT16):
    """Identity matrix, shaped ``(*batch_shape, C, C)``, memoized."""
    batch_shape = tuple(int(b) for b in batch_shape)
    key = ("eye", chunk_size, batch_shape, str(dtype))

    def build():
        return _upload(np.eye(chunk_size, dtype=np.float32), batch_shape, chunk_size, dtype)

    return _const_tile(key, build)


def clear_const_cache():
    """Drop memoized constants (call before closing the device/mesh)."""
    _CONST_CACHE.clear()
