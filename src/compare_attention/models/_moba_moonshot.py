"""MoonshotAI MoBA routing and softmax merge, adapted for FlashAttention Turing."""

import torch
from torch import Tensor

from compare_attention.models._moba_turing import (
    CausalAttention,
    validate_offsets,
    validate_tensors,
    varlen_backward,
    varlen_forward,
)


def calc_chunks(cu_seqlen, moba_chunk_size):
    """calc chunks that needs moba attention"""

    # batch_sizes[batch_idx] = batch size ( seqlen ) of batch idx
    batch_sizes = cu_seqlen[1:] - cu_seqlen[:-1]
    # batch_num_chunk[batch_idx] = how many chunk in batch idx
    batch_num_chunk = (batch_sizes + (moba_chunk_size - 1)) // moba_chunk_size
    # cu_num_chunk[batch_idx] = first chunk id of this batch
    cu_num_chunk = torch.ones(
        batch_num_chunk.numel() + 1,
        device=cu_seqlen.device,
        dtype=batch_num_chunk.dtype,
    )
    cu_num_chunk[1:] = batch_num_chunk.cumsum(dim=0)
    # total chunk ( for all batch )
    num_chunk = cu_num_chunk[-1]
    # chunk_sizes[chunk_idx] = chunk_size of chunk idx
    chunk_sizes = torch.full(
        (num_chunk + 1,), moba_chunk_size, dtype=torch.int32, device=cu_seqlen.device
    )
    chunk_sizes[0] = 0  # for calc cu chunk
    batch_last_chunk_size = batch_sizes - (batch_num_chunk - 1) * moba_chunk_size
    chunk_sizes[cu_num_chunk[1:]] = batch_last_chunk_size
    # cu_chunk[chunk_idx] = the start chunk offset of chunk idx
    cu_chunk = chunk_sizes.cumsum(dim=-1, dtype=torch.int32)
    # chunk_to_batch[chunk_idx] = batch idx of the chunk idx
    chunk_to_batch = torch.zeros((num_chunk,), dtype=torch.int32, device=cu_seqlen.device)
    chunk_to_batch[cu_num_chunk[1:-1]] = 1
    chunk_to_batch = chunk_to_batch.cumsum(dim=0, dtype=torch.int32)

    """ filter chunks that need moba attn """

    # filter chunks ( remove last chunk of each batch )
    # filtered_chunk_indices: chunk index list that excludes the last chunk of each batch
    chunk_to_remove = cu_num_chunk[1:] - 1
    chunk_to_remain = torch.ones((num_chunk,), dtype=torch.bool, device=cu_seqlen.device)
    chunk_to_remain[chunk_to_remove] = False
    filtered_chunk_indices = chunk_to_remain.nonzero(as_tuple=True)[0]
    num_filtered_chunk = len(filtered_chunk_indices)

    return (
        cu_chunk,
        filtered_chunk_indices,
        num_filtered_chunk,
        chunk_to_batch,
    )


class MixedAttention(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        q,
        k,
        v,
        self_attn_cu_seqlen,
        moba_q,
        moba_kv,
        moba_cu_seqlen_q,
        moba_cu_seqlen_kv,
        max_seqlen,
        moba_chunk_size,
        moba_q_sh_indices,
    ):
        self_max = min(max_seqlen, moba_chunk_size)
        routed_max = int(moba_cu_seqlen_q.diff().max())
        ctx.self_max = self_max
        ctx.routed_max = routed_max
        ctx.moba_chunk_size = moba_chunk_size
        ctx.softmax_scale = softmax_scale = q.shape[-1] ** -0.5

        self_attn_out_sh, self_attn_lse_hs = varlen_forward(
            q,
            k,
            v,
            self_attn_cu_seqlen,
            self_attn_cu_seqlen,
            self_max,
            self_max,
            softmax_scale,
            True,
        )
        moba_attn_out, moba_attn_lse_hs = varlen_forward(
            moba_q,
            moba_kv[:, 0],
            moba_kv[:, 1],
            moba_cu_seqlen_q,
            moba_cu_seqlen_kv,
            routed_max,
            moba_chunk_size,
            softmax_scale,
            False,
        )

        # convert lse shape hs -> sh ( follow the legacy mix attn logic )
        self_attn_lse_sh = self_attn_lse_hs.t().contiguous()
        moba_attn_lse = moba_attn_lse_hs.t().contiguous()

        # output buffer [S, H, D], same shape as q
        output = torch.zeros(
            (q.shape[0], q.shape[1], q.shape[2]), device=q.device, dtype=torch.float32
        )

        # flatten vS & H for index ops
        output_2d = output.view(-1, q.shape[2])

        # calc mixed_lse
        # minus max lse to avoid exp explosion
        max_lse_1d = self_attn_lse_sh.view(-1)
        max_lse_1d = max_lse_1d.index_reduce(0, moba_q_sh_indices, moba_attn_lse.view(-1), "amax")
        self_attn_lse_sh = self_attn_lse_sh - max_lse_1d.view_as(self_attn_lse_sh)
        moba_attn_lse = (
            moba_attn_lse.view(-1)
            .sub(max_lse_1d.index_select(0, moba_q_sh_indices))
            .reshape_as(moba_attn_lse)
        )

        mixed_attn_se_sh = self_attn_lse_sh.exp()
        moba_attn_se = moba_attn_lse.exp()

        mixed_attn_se_sh.view(-1).index_add_(0, moba_q_sh_indices, moba_attn_se.view(-1))
        mixed_attn_lse_sh = mixed_attn_se_sh.log()

        # add attn output
        factor = (self_attn_lse_sh - mixed_attn_lse_sh).exp()  # [ vS, H ]
        self_attn_out_sh = self_attn_out_sh * factor.unsqueeze(-1)
        output_2d += self_attn_out_sh.reshape_as(output_2d)

        # add moba output
        mixed_attn_lse = (
            mixed_attn_lse_sh.view(-1).index_select(0, moba_q_sh_indices).view_as(moba_attn_lse)
        )
        factor = (moba_attn_lse - mixed_attn_lse).exp()  # [ vS, H ]
        moba_attn_out = moba_attn_out * factor.unsqueeze(-1)
        raw_attn_out = moba_attn_out.view(-1, moba_attn_out.shape[-1])
        output_2d.index_add_(0, moba_q_sh_indices, raw_attn_out)
        output = output.to(q.dtype)
        # add back max lse
        mixed_attn_lse_sh = mixed_attn_lse_sh + max_lse_1d.view_as(mixed_attn_se_sh)
        ctx.save_for_backward(
            output,
            mixed_attn_lse_sh,
            q,
            k,
            v,
            self_attn_cu_seqlen,
            moba_q,
            moba_kv,
            moba_cu_seqlen_q,
            moba_cu_seqlen_kv,
            moba_q_sh_indices,
        )

        return output

    @staticmethod
    def backward(ctx, d_output):

        moba_chunk_size = ctx.moba_chunk_size
        softmax_scale = ctx.softmax_scale

        (
            output,
            mixed_attn_vlse_sh,
            q,
            k,
            v,
            self_attn_cu_seqlen,
            moba_q,
            moba_kv,
            moba_cu_seqlen_q,
            moba_cu_seqlen_kv,
            moba_q_sh_indices,
        ) = ctx.saved_tensors

        d_output = d_output.contiguous()

        dq, dk, dv = varlen_backward(
            d_output,
            q,
            k,
            v,
            output,
            mixed_attn_vlse_sh.T.contiguous(),
            self_attn_cu_seqlen,
            self_attn_cu_seqlen,
            ctx.self_max,
            ctx.self_max,
            softmax_scale,
            True,
        )

        headdim = q.shape[-1]
        d_moba_output = d_output.view(-1, headdim).index_select(0, moba_q_sh_indices).unsqueeze(1)
        moba_output = output.view(-1, headdim).index_select(0, moba_q_sh_indices).unsqueeze(1)

        mixed_attn_vlse = mixed_attn_vlse_sh.view(-1).index_select(0, moba_q_sh_indices).view(1, -1)

        dmq, dmk, dmv = varlen_backward(
            d_moba_output,
            moba_q,
            moba_kv[:, 0],
            moba_kv[:, 1],
            moba_output,
            mixed_attn_vlse,
            moba_cu_seqlen_q,
            moba_cu_seqlen_kv,
            ctx.routed_max,
            moba_chunk_size,
            softmax_scale,
            False,
        )

        dmkv = torch.stack((dmk, dmv), dim=1)
        return dq, dk, dv, None, dmq, dmkv, None, None, None, None, None


@torch.no_grad()
def _select_blocks(
    q: Tensor,
    filtered_keys: Tensor,
    chunk_ends: Tensor,
    sequence_ends: Tensor,
    top_k: int,
) -> Tensor:
    """Select past blocks per head and token, in filtered chunk order."""
    with torch.autocast(device_type=q.device.type, enabled=False):
        representatives = filtered_keys.mean(dim=1).float()
        gate = torch.einsum("nhd,shd->nhs", representatives, q.float())
    token = torch.arange(q.size(0), device=q.device)
    invalid = (token < chunk_ends[:, None]) | (token >= sequence_ends[:, None])
    gate.masked_fill_(invalid[:, None], -torch.inf)
    chosen = gate.topk(top_k, dim=0, sorted=False).indices
    selected = torch.zeros_like(gate, dtype=torch.bool).scatter_(0, chosen, True)
    return selected & ~gate.isinf()


@torch.compiler.disable
def moba_attn_varlen(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    cu_seqlens: Tensor,
    max_seqlen: int,
    moba_chunk_size: int,
    moba_topk: int,
) -> Tensor:
    """Run causal MoBA on packed [token, head, head_dim] tensors."""
    validate_tensors(q, k, v)
    if q.shape != k.shape or k.shape != v.shape:
        raise ValueError("MoBA requires Q/K/V with the same shape")
    if moba_chunk_size < 1 or moba_topk < 1:
        raise ValueError("MoBA block size and top_k must be positive")
    validate_offsets(cu_seqlens, q, max_seqlen)
    cu_chunk, candidates, num_candidates, chunk_to_batch = calc_chunks(cu_seqlens, moba_chunk_size)

    # top_k includes the current block. Upstream uses whole-sequence causal attention
    # when there are no selected past blocks anywhere in the batch.
    past_top_k = min(moba_topk - 1, num_candidates)
    if past_top_k == 0:
        return CausalAttention.apply(q, k, v, cu_seqlens, max_seqlen)

    tokens, heads, head_dim = q.shape
    block_tokens = cu_chunk[candidates, None] + torch.arange(moba_chunk_size, device=q.device)
    filtered_keys = k[block_tokens]
    selected = _select_blocks(
        q,
        filtered_keys,
        cu_chunk[candidates + 1],
        cu_seqlens[chunk_to_batch[candidates] + 1],
        past_top_k,
    )

    # Query groups are ordered by (block, head). Drop groups with no routed queries.
    _, query_indices = selected.flatten(1).nonzero(as_tuple=True)
    group_lengths = selected.sum(dim=-1).flatten()
    valid_groups = group_lengths > 0
    if query_indices.numel() == 0:
        return CausalAttention.apply(q, k, v, cu_seqlens, max_seqlen)
    routed_q = q.transpose(0, 1).reshape(-1, head_dim)[query_indices].unsqueeze(1)
    query_sh_indices = query_indices % tokens * heads + query_indices // tokens

    routed_kv = torch.stack((filtered_keys, v[block_tokens]), dim=3).transpose(1, 2)
    routed_kv = routed_kv.reshape(-1, moba_chunk_size, 2, head_dim)[valid_groups]
    routed_kv = routed_kv.flatten(0, 1).unsqueeze(2)
    q_lengths = group_lengths[valid_groups]
    q_offsets = torch.cat((q_lengths.new_zeros(1), q_lengths.cumsum(0))).to(torch.int32)
    kv_offsets = (
        torch.arange(q_lengths.numel() + 1, device=q.device, dtype=torch.int32) * moba_chunk_size
    )

    return MixedAttention.apply(
        q,
        k,
        v,
        cu_chunk,
        routed_q,
        routed_kv,
        q_offsets,
        kv_offsets,
        max_seqlen,
        moba_chunk_size,
        query_sh_indices,
    )
