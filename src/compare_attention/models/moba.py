"""MoBA in the GPT-2 attention slot."""

import torch
from torch import Tensor, nn

from compare_attention.models.config import GPT2Config


class MoBAAttention(nn.Module):
    def __init__(self, config: GPT2Config) -> None:
        super().__init__()
        self.config = config
        self.qkv_proj = nn.Linear(config.n_embd, 3 * config.n_embd, bias=config.bias)
        self.out_proj = nn.Linear(config.n_embd, config.n_embd, bias=config.bias)
        self.resid_dropout = nn.Dropout(config.dropout)

    def forward(self, x: Tensor) -> Tensor:
        # The upstream CUDA dependency is needed only when running MoBA.
        # pylint: disable-next=import-outside-toplevel
        from compare_attention.models._moba_moonshot import moba_attn_varlen

        batch, length, width = x.shape
        heads = self.config.n_head
        head_dim = self.config.n_embd // heads
        qkv = self.qkv_proj(x).reshape(batch * length, 3, heads, head_dim)
        q, k, v = qkv.transpose(0, 1).contiguous().unbind(dim=0)
        cu_seqlens = torch.arange(batch + 1, dtype=torch.int32, device=q.device) * length
        output = moba_attn_varlen(
            q,
            k,
            v,
            cu_seqlens=cu_seqlens,
            max_seqlen=length,
            moba_chunk_size=self.config.moba_block_size,
            moba_topk=self.config.moba_top_k,
        )
        return self.resid_dropout(self.out_proj(output.reshape(batch, length, width)))
