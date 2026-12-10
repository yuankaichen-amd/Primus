###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Qwen4 full-attention layer (HF ``Qwen4MoeTextAttention``): gated GQA + QSA sparse keys.

Per token: ``q, gate = q_proj(x)`` per head, zero-centred RMSNorm on q and k per head, partial
neox RoPE, attention over the indexer selection plus the unfinished tail block,
``out * sigmoid(gate)``, ``o_proj``.

TP shards heads. ``linear_qkv`` is one column-parallel GEMM whose per-rank output is
``[q_proj_r | k_proj_r | v_proj_r]`` (rank ``r``'s heads of each HF projection; a ``q_proj``
head is ``[q (head_dim) | gate (head_dim)]``). ``o_proj`` is row-parallel. Under SP the indexer
gets its own no-grad all-gather of the layer input.

Context parallelism (planned): all-gather K/V and the index keys across CP, keep local
queries, offset the selection to global packed indices (as Primus' GLM DSA does).
"""

from __future__ import annotations

from typing import Optional

import torch
from megatron.core import tensor_parallel
from megatron.core.packed_seq_params import PackedSeqParams
from megatron.core.transformer.module import MegatronModule
from torch import Tensor

from primus.backends.megatron.core.transformer.qwen4_moe.gdn import head_shared_weight
from primus.backends.megatron.core.transformer.qwen4_moe.kernels.qsa_block_sparse_attn import (
    qsa_block_sparse_attention_triton,
)
from primus.backends.megatron.core.transformer.qwen4_moe.qsa_indexer import (
    PackedBlockLayout,
    Qwen4QSAIndexer,
)
from primus.backends.megatron.core.transformer.qwen4_moe.rope import apply_partial_neox_rope

__all__ = ["Qwen4Attention", "qsa_block_form"]


def _zc_rmsnorm_heads(x: Tensor, weight: Tensor, eps: float) -> Tensor:
    xf = x.float()
    out = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps) * (1.0 + weight.float())
    return out.to(x.dtype)


@torch.no_grad()
def qsa_block_form(selection: Tensor, positions: Tensor, cu_seqlens: Tensor, compress_ratio: int):
    """Indexer selection ``[T, budget]`` -> merged selection with the tail block, in the
    block-bitmap form ``qsa_block_sparse_attention_triton`` consumes."""
    T = positions.numel()
    r = compress_ratio
    seq_start = torch.arange(T, device=positions.device) - positions
    tail_pos = ((positions + 1) // r * r).unsqueeze(1) + torch.arange(r, device=positions.device).unsqueeze(0)
    tail_idx = torch.where(tail_pos <= positions.unsqueeze(1), seq_start.unsqueeze(1) + tail_pos, -1)
    merged = torch.cat([selection, tail_idx.to(selection.dtype)], dim=1)
    pack_pos = torch.arange(T, device=positions.device).unsqueeze(1)
    ok = (merged >= seq_start.unsqueeze(1)) & (merged <= pack_pos) & (merged >= 0)
    merged = torch.where(ok, merged, torch.full_like(merged, -1))

    layout = PackedBlockLayout(cu_seqlens, positions, r)
    blk_base = layout.token_block_start.to(torch.int32)
    tok_base = layout.token_start.to(torch.int32)
    sel_bitmap = torch.zeros(T, layout.num_blocks, dtype=torch.uint8, device=positions.device)
    valid = merged >= 0
    if bool(valid.any()):
        rows = torch.arange(T, device=positions.device).unsqueeze(1).expand_as(merged)
        blk = blk_base.unsqueeze(1).long() + (merged - tok_base.unsqueeze(1)).div(r, rounding_mode="floor")
        sel_bitmap[rows[valid], blk[valid].long().clamp_(0, layout.num_blocks - 1)] = 1
    hi = (positions + seq_start).to(torch.int32)
    return (
        sel_bitmap,
        tok_base,
        hi,
        blk_base,
        tok_base,
        layout.block_first_token.to(torch.int32),
        layout.block_last_token.to(torch.int32),
    )


class Qwen4Attention(MegatronModule):
    def __init__(self, config, layer_number: int, tp_group=None) -> None:
        super().__init__(config=config)
        self.layer_number = layer_number
        self.tp_group = tp_group
        self.tp_size = tp_group.size() if tp_group is not None else 1
        self.head_dim = int(config.kv_channels)
        nq, nkv = int(config.num_attention_heads), int(config.num_query_groups)
        if nq % self.tp_size or nkv % self.tp_size:
            raise ValueError(f"attention heads ({nq} q, {nkv} kv) must divide TP={self.tp_size}")
        self.nq_local, self.nkv_local = nq // self.tp_size, nkv // self.tp_size
        self.eps = float(config.layernorm_epsilon)
        self.compress_ratio = int(config.indexer_compress_ratio)
        self.softmax_scale = self.head_dim**-0.5

        self.linear_qkv = tensor_parallel.ColumnParallelLinear(
            config.hidden_size,
            (2 * nq + 2 * nkv) * self.head_dim,
            config=config,
            init_method=config.init_method,
            bias=False,
            gather_output=False,
            skip_bias_add=True,
            tp_group=tp_group,
        )
        device = torch.cuda.current_device() if torch.cuda.is_available() else None
        self.q_layernorm_weight = torch.nn.Parameter(torch.zeros(self.head_dim, device=device, dtype=config.params_dtype))
        self.k_layernorm_weight = torch.nn.Parameter(torch.zeros(self.head_dim, device=device, dtype=config.params_dtype))
        self.indexer = Qwen4QSAIndexer(config, layer_number)
        self.o_proj = tensor_parallel.RowParallelLinear(
            nq * self.head_dim,
            config.hidden_size,
            config=config,
            init_method=config.output_layer_init_method,
            bias=False,
            input_is_parallel=True,
            skip_bias_add=True,
            tp_group=tp_group,
        )

    def forward(
        self,
        hidden_states: Tensor,
        positions: Tensor,
        inv_freq: Tensor,
        packed_seq_params: Optional[PackedSeqParams] = None,
    ) -> Tensor:
        """``hidden_states`` ``[s(/tp), b, h]``; ``positions`` ``[b * s]`` (packed, per sequence)."""
        indexer_in = hidden_states
        if self.config.sequence_parallel and self.tp_size > 1:
            with torch.no_grad():
                indexer_in = tensor_parallel.gather_from_sequence_parallel_region(
                    hidden_states, tensor_parallel_output_grad=False, group=self.tp_group
                )
        qkv, _ = self.linear_qkv(hidden_states)  # [s, b, local]
        s, b = qkv.shape[:2]
        d = self.head_dim
        q_gate, k, v = torch.split(
            qkv, [2 * self.nq_local * d, self.nkv_local * d, self.nkv_local * d], dim=-1
        )
        q_gate = q_gate.reshape(s, b, self.nq_local, 2 * d)
        q, gate = q_gate[..., :d], q_gate[..., d:]
        q = _zc_rmsnorm_heads(q, head_shared_weight(self.q_layernorm_weight, self.tp_group), self.eps)
        k = _zc_rmsnorm_heads(
            k.reshape(s, b, self.nkv_local, d), head_shared_weight(self.k_layernorm_weight, self.tp_group), self.eps
        )
        v = v.reshape(s, b, self.nkv_local, d)

        cu = packed_seq_params.cu_seqlens_q if packed_seq_params is not None else None
        if cu is not None and b != 1:
            raise ValueError("packed Qwen4 attention expects micro-batch dim 1")
        outs = []
        for i in range(b):
            pos = positions[i * s : (i + 1) * s] if positions.numel() == b * s else positions
            cu_i = cu if cu is not None else torch.tensor([0, s], device=q.device, dtype=torch.int32)
            qi = apply_partial_neox_rope(q[:, i], pos, inv_freq)
            ki = apply_partial_neox_rope(k[:, i], pos, inv_freq)
            selection = self.indexer(indexer_in[:, i], pos, inv_freq, cu_i)
            form = qsa_block_form(selection, pos, cu_i, self.compress_ratio)
            o = qsa_block_sparse_attention_triton(
                qi, ki, v[:, i], *form, self.softmax_scale, self.compress_ratio
            )
            outs.append(o.to(qi.dtype).reshape(s, self.nq_local * d))
        out = torch.stack(outs, dim=1)
        out = out * torch.sigmoid(gate.reshape(s, b, self.nq_local * d))
        out, _ = self.o_proj(out)
        return out
