"""A vectorised forward for Qwen4's QSA indexer (transformers ``qwen4_exp``).

The transformers indexer scores key blocks in a Python loop over every query
of every sequence, so a prefill of ``L`` tokens costs ``L`` iterations per
sparse-attention layer.  :func:`indexer_forward` computes the same mask:

* **Batched path.** One unpadded sequence whose mask is the plain causal
  prefix (optionally after cached tokens).  All queries see the same key
  blocks (consecutive positions), so the block keys are pooled once and
  scored for all queries together, in query chunks.
* **Exactness.** Batched and per-query matrix products may differ in the
  last bits, and ``topk`` breaks exact ties in an unspecified order.  A
  query whose ``block_topk``-th and next score are closer than a relative
  ``1e-4`` (including exact ties, e.g. blocks all scored 0 by the ReLU) is
  recomputed with the original per-query operations, so the mask equals the
  original one.
* **Fallback.** Batches, padding or any other mask go through the original
  per-query loop (reimplemented here on the same tensors, because the key
  cache must be updated exactly once).

:func:`install` replaces ``Qwen4ExpTextQSAIndexer.forward`` only when the
installed source is the version this module was checked against
(``CHECKED_SOURCE_SHA1``); otherwise it leaves the original in place.
"""
from __future__ import annotations

import hashlib
import inspect
import logging
import math
from typing import Any, Optional

logger = logging.getLogger(__name__)

# SHA-1 of ``inspect.getsource(Qwen4ExpTextQSAIndexer.forward)`` in the
# transformers release the batched path was verified against (5.16.1).
CHECKED_SOURCE_SHA1 = "959855cf33a0de5d0357cd73a7d995c91dc1e0f2"
REL_TOL = 1e-4
_ORIGINAL: Optional[Any] = None


def _module():
    from transformers.models.qwen4_exp import modeling_qwen4_exp

    return modeling_qwen4_exp


def source_sha1() -> str:
    """SHA-1 of the installed transformers indexer forward (the original)."""
    forward = _ORIGINAL if _ORIGINAL is not None else _module().Qwen4ExpTextQSAIndexer.forward
    return hashlib.sha1(inspect.getsource(forward).encode("utf-8")).hexdigest()


def installed() -> bool:
    return _ORIGINAL is not None


def install(*, force: bool = False) -> bool:
    """Use the vectorised forward; ``False`` (original kept) on an unchecked version."""
    global _ORIGINAL
    if _ORIGINAL is not None:
        return True
    cls = _module().Qwen4ExpTextQSAIndexer
    digest = source_sha1()
    if digest != CHECKED_SOURCE_SHA1 and not force:
        logger.warning("QSA indexer source changed (sha1 %s); keeping the original per-query loop", digest)
        return False
    _ORIGINAL = cls.forward
    cls.forward = indexer_forward
    return True


def uninstall() -> None:
    global _ORIGINAL
    if _ORIGINAL is not None:
        _module().Qwen4ExpTextQSAIndexer.forward = _ORIGINAL
        _ORIGINAL = None


# ---------------------------------------------------------------------------
# Forward
# ---------------------------------------------------------------------------

def _queries_and_keys(self: Any, hidden_states: Any, position_embeddings: Any, past_key_values: Any):
    rotary = _module().apply_rotary_pos_emb
    batch_size, seq_length, _ = hidden_states.shape
    hidden_shape = (batch_size, seq_length, -1, self.index_head_dim)
    full_cos, full_sin = position_embeddings
    current_cos, current_sin = full_cos[:, -seq_length:, :], full_sin[:, -seq_length:, :]
    qk = self.index_qk_proj(hidden_states)
    q, token_k = qk.split(
        [self.index_n_heads * self.index_head_dim, self.index_kv_heads * self.index_head_dim], dim=-1,
    )
    q, raw_keys = q.reshape(*hidden_shape), token_k.reshape(*hidden_shape).squeeze(2)
    q = self.q_layernorm(q)
    q = rotary(q, cos=current_cos, sin=current_sin, unsqueeze_dim=2)
    if past_key_values is not None:
        raw_keys = past_key_values.update_indexer(raw_keys, self.layer_idx)
    return q, raw_keys, full_cos, full_sin


def _query_blocks(self: Any, q_row: Any, block_keys: Any, n_blocks: int) -> Any:
    """Selected block indices of one query, with the original operations."""
    scores = (q_row.float() @ block_keys[:n_blocks].float().transpose(-1, -2)).transpose(-1, -2)
    scores = scores.relu().sum(dim=-1) / math.sqrt(self.index_head_dim)
    return scores.topk(min(self.block_topk, n_blocks), dim=0).indices


def _pooled_block_keys(self: Any, keys: Any, token_indices: Any, cos: Any, sin: Any) -> Any:
    """Pooled, normed, rotated keys of the blocks ``token_indices`` (n, ratio)."""
    rotary = _module().apply_rotary_pos_emb
    groups = keys.index_select(0, token_indices.flatten()).view(*token_indices.shape, self.index_head_dim)
    pooled = self.k_layernorm(groups.float().mean(dim=1).to(keys.dtype))
    starts = token_indices[:, 0]
    return rotary(pooled.unsqueeze(1), cos=cos.index_select(0, starts), sin=sin.index_select(0, starts)).squeeze(1)


def _loop_mask(self: Any, q: Any, raw_keys: Any, full_cos: Any, full_sin: Any, visible: Any) -> Any:
    """The original per-query selection, as a boolean ``(B, S, K)`` mask."""
    import torch

    batch_size, seq_length = q.shape[:2]
    kv_length = visible.shape[-1]
    out = torch.zeros((batch_size, seq_length, kv_length), dtype=torch.bool, device=q.device)
    for b in range(batch_size):
        for query in range(seq_length):
            local = torch.nonzero(visible[b, 0, query], as_tuple=False).flatten()
            n_blocks = local.shape[-1] // self.compress_ratio
            if n_blocks > 0:
                tokens = local[: n_blocks * self.compress_ratio].view(n_blocks, self.compress_ratio)
                keys = _pooled_block_keys(self, raw_keys[b], tokens, full_cos[b], full_sin[b])
                chosen = _query_blocks(self, q[b, query], keys, n_blocks)
                out[b, query, tokens.index_select(0, chosen).flatten()] = True
            out[b, query, local[n_blocks * self.compress_ratio:]] = True
    return out


def _batched_mask(self: Any, q: Any, raw_keys: Any, full_cos: Any, full_sin: Any) -> Any:
    """Selection for one causal, unpadded sequence; ``(1, S, K)``."""
    import torch

    seq_length = q.shape[1]
    kv_length = raw_keys.shape[1]
    ratio, top = int(self.compress_ratio), int(self.block_topk)
    device = q.device
    max_blocks = kv_length // ratio
    lengths = torch.arange(kv_length - seq_length, kv_length, device=device) + 1   # visible keys per query
    complete = lengths // ratio
    tokens = torch.arange(max_blocks * ratio, device=device).view(max_blocks, ratio)
    block_sel = torch.zeros((seq_length, max(max_blocks, 1)), dtype=torch.bool, device=device)
    if max_blocks > 0:
        keys = _pooled_block_keys(self, raw_keys[0], tokens, full_cos[0], full_sin[0]).float()
        block_index = torch.arange(max_blocks, device=device)
        k = min(top, max_blocks)
        chunk = max(1, (1 << 24) // max(int(q.shape[2]) * max_blocks, 1))
        for lo in range(0, seq_length, chunk):
            hi = min(lo + chunk, seq_length)
            scores = torch.einsum("shd,bd->sbh", q[0, lo:hi].float(), keys).relu().sum(dim=-1)
            scores = scores / math.sqrt(self.index_head_dim)
            n = complete[lo:hi]
            scores = scores.masked_fill(block_index.view(1, -1) >= n.view(-1, 1), float("-inf"))
            values, chosen = scores.topk(k, dim=-1)
            rows = torch.arange(hi - lo, device=device).view(-1, 1).expand_as(chosen)
            keep = chosen < n.view(-1, 1)
            block_sel[lo:hi][rows[keep], chosen[keep]] = True
            # Queries whose selection boundary is a (near) tie: recompute exactly.
            if max_blocks > k:
                sorted_scores = scores.topk(k + 1, dim=-1).values
                kth, nxt = sorted_scores[:, k - 1], sorted_scores[:, k]
                fragile = (n > k) & ((kth - nxt).abs() <= REL_TOL * kth.abs().clamp_min(1.0))
                for offset in torch.nonzero(fragile, as_tuple=False).flatten().tolist():
                    query = lo + offset
                    n_q = int(complete[query])
                    exact = _query_blocks(self, q[0, query], keys.to(raw_keys.dtype), n_q)
                    block_sel[query].zero_()
                    block_sel[query, exact] = True
    positions = torch.arange(kv_length, device=device)
    in_blocks = positions.view(1, -1) < (complete * ratio).view(-1, 1)
    tail = ~in_blocks & (positions.view(1, -1) < lengths.view(-1, 1))
    blocks_of = (positions // ratio).clamp_max(max(max_blocks, 1) - 1)
    selected = (in_blocks & block_sel[:, blocks_of]) | tail
    return selected.unsqueeze(0)


def _is_causal_prefix(visible: Any, seq_length: int) -> bool:
    import torch

    if visible.shape[0] != 1:
        return False
    kv_length = visible.shape[-1]
    rows = torch.arange(kv_length - seq_length, kv_length, device=visible.device).view(-1, 1)
    causal = torch.arange(kv_length, device=visible.device).view(1, -1) <= rows
    return bool(torch.equal(visible[0, 0], causal))


def indexer_forward(self: Any, hidden_states: Any, position_embeddings: Any, attention_mask: Any,
                    past_key_values: Any) -> Any:
    """Drop-in for ``Qwen4ExpTextQSAIndexer.forward`` (same mask)."""
    import torch

    q, raw_keys, full_cos, full_sin = _queries_and_keys(self, hidden_states, position_embeddings,
                                                        past_key_values)
    visible = attention_mask if attention_mask.dtype == torch.bool else attention_mask == 0
    seq_length = hidden_states.shape[1]
    if seq_length > 1 and _is_causal_prefix(visible, seq_length):
        selected = _batched_mask(self, q, raw_keys, full_cos, full_sin)
    else:
        selected = _loop_mask(self, q, raw_keys, full_cos, full_sin, visible)
    selected = selected.unsqueeze(1)
    if attention_mask.is_floating_point():
        min_dtype = torch.finfo(attention_mask.dtype).min
        return torch.where(selected, attention_mask.new_zeros(()), min_dtype)
    return selected
