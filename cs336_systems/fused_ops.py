"""Memory- and compute-efficient ops for distributed LLM training (Chunked Linear CE, FlashAttention patching, AC)."""

from __future__ import annotations

import math
from functools import partial

import torch
import torch.nn.functional as F
from einops import rearrange
from torch.utils.checkpoint import checkpoint

from cs336_basics.model import BasicsTransformerLM, CausalMultiHeadSelfAttention, Linear
from cs336_systems.flash_attention import FlashAttentionPyTorch, FlashAttentionTriton


class ChunkedLinearCrossEntropy(torch.autograd.Function):
    """Fused/chunked LM-head projection + cross-entropy loss that never materializes full [B, T, V] logits."""

    @staticmethod
    def forward(
        ctx,
        hidden_states: torch.Tensor,
        weight: torch.Tensor,
        targets: torch.Tensor,
        chunk_size: int = 1024,
        ignore_index: int = -100,
    ) -> torch.Tensor:
        orig_shape = hidden_states.shape
        d_model = orig_shape[-1]
        h_2d = hidden_states.reshape(-1, d_model)
        t_1d = targets.reshape(-1)
        num_tokens = h_2d.shape[0]

        total_loss = torch.zeros((), device=hidden_states.device, dtype=torch.float32)
        valid_tokens = 0

        for start in range(0, num_tokens, chunk_size):
            end = min(start + chunk_size, num_tokens)
            h_chunk = h_2d[start:end]
            t_chunk = t_1d[start:end]
            valid_mask = t_chunk != ignore_index
            chunk_valid = int(valid_mask.sum().item())
            if chunk_valid == 0:
                continue

            logits = torch.matmul(h_chunk, weight.t()).float()
            loss_chunk = F.cross_entropy(logits, t_chunk, ignore_index=ignore_index, reduction="sum")
            total_loss = total_loss + loss_chunk
            valid_tokens += chunk_valid

        mean_loss = total_loss / max(1, valid_tokens)

        ctx.save_for_backward(hidden_states, weight, targets)
        ctx.chunk_size = chunk_size
        ctx.ignore_index = ignore_index
        ctx.valid_tokens = max(1, valid_tokens)
        return mean_loss

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        hidden_states, weight, targets = ctx.saved_tensors
        chunk_size = ctx.chunk_size
        ignore_index = ctx.ignore_index
        valid_tokens = ctx.valid_tokens

        orig_shape = hidden_states.shape
        d_model = orig_shape[-1]
        h_2d = hidden_states.reshape(-1, d_model)
        t_1d = targets.reshape(-1)
        num_tokens = h_2d.shape[0]

        grad_h_2d = torch.empty_like(h_2d)
        grad_w_acc = torch.zeros(weight.shape, device=weight.device, dtype=torch.float32)
        scale = grad_output.float() / float(valid_tokens)

        for start in range(0, num_tokens, chunk_size):
            end = min(start + chunk_size, num_tokens)
            h_chunk = h_2d[start:end]
            t_chunk = t_1d[start:end]
            valid_mask = t_chunk != ignore_index

            if not torch.any(valid_mask):
                grad_h_2d[start:end].zero_()
                continue

            logits = torch.matmul(h_chunk, weight.t()).float()
            probs = torch.softmax(logits, dim=-1)

            # Subtract 1 at target positions for valid tokens
            safe_targets = torch.where(valid_mask, t_chunk, torch.zeros_like(t_chunk))
            probs.scatter_add_(
                1,
                safe_targets.unsqueeze(1),
                torch.where(valid_mask, -1.0, 0.0).unsqueeze(1).to(probs.dtype),
            )
            probs.mul_(valid_mask.unsqueeze(1).to(probs.dtype))
            probs.mul_(scale)

            d_logits = probs.to(weight.dtype)
            grad_h_2d[start:end] = torch.matmul(d_logits, weight)
            grad_w_acc.addmm_(d_logits.float().t(), h_chunk.float())

        return grad_h_2d.reshape(orig_shape), grad_w_acc.to(weight.dtype), None, None, None


class ChunkedLMHead(Linear):
    """Drop-in subclass of cs336_basics.model.Linear that fuses LM-head + cross-entropy when targets are given.

    Because it inherits from `cs336_basics.model.Linear`, it is automatically discovered and sharded by FSDP!
    """

    def __init__(self, d_in: int, d_out: int, chunk_size: int = 1024):
        super().__init__(d_in, d_out)
        self.chunk_size = chunk_size
        self._targets: torch.Tensor | None = None

    def set_targets(self, targets: torch.Tensor | None) -> None:
        self._targets = targets

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self._targets is not None:
            targets = self._targets
            self._targets = None
            return ChunkedLinearCrossEntropy.apply(x, self.weight, targets, self.chunk_size)
        return F.linear(x, self.weight)


def _fast_linear_forward(self: Linear, x: torch.Tensor) -> torch.Tensor:
    """Replace einops.einsum Linear forward with cuBLAS F.linear for better speed and torch.compile fusion."""
    return F.linear(x, self.weight)


def _make_fast_attn_forward(attn_backend: str):
    """Create an optimized CausalMultiHeadSelfAttention.forward that avoids O(T^2) mask allocation."""

    def fast_attn_forward(self: CausalMultiHeadSelfAttention, x: torch.Tensor, token_positions: torch.Tensor | None = None):
        *batch_dims, sequence_length, d_model = x.size()
        assert d_model == self.d_model

        Q = self.q_proj(x)
        K = self.k_proj(x)
        V = self.v_proj(x)

        Q, K, V = (rearrange(t, "... seq (heads d) -> ... heads seq d", heads=self.num_heads) for t in (Q, K, V))

        if self.positional_encoder is not None:
            if token_positions is not None:
                token_positions = rearrange(token_positions, "... seq -> ... 1 seq")
            in_dtype = Q.dtype
            Q = self.positional_encoder(Q, token_positions).to(in_dtype)
            K = self.positional_encoder(K, token_positions).to(in_dtype)

        if attn_backend == "sdpa":
            attn_output = F.scaled_dot_product_attention(Q, K, V, is_causal=True)
        elif attn_backend == "triton":
            attn_output = FlashAttentionTriton.apply(Q, K, V, True)
        elif attn_backend == "pytorch_fa2":
            attn_output = FlashAttentionPyTorch.apply(Q, K, V, True)
        else:
            # Naive reference fallback
            scale = 1.0 / math.sqrt(self.d_k)
            scores = torch.matmul(Q, K.transpose(-2, -1)) * scale
            mask = torch.tril(torch.ones((sequence_length, sequence_length), device=x.device, dtype=torch.bool))
            scores = scores.masked_fill(~mask, float("-inf"))
            attn_weights = torch.softmax(scores.float(), dim=-1).to(Q.dtype)
            attn_output = torch.matmul(attn_weights, V)

        attn_output = rearrange(attn_output, "... heads seq d_v -> ... seq (heads d_v)").contiguous()
        return self.output_proj(attn_output)

    return fast_attn_forward


def optimize_transformer_lm(
    model: BasicsTransformerLM,
    attn_backend: str = "sdpa",
    use_chunked_ce: bool = True,
    ce_chunk_size: int = 1024,
    activation_checkpointing: str = "none",
    compile_blocks: bool = False,
) -> BasicsTransformerLM:
    """Apply leaderboard-inspired memory and speed optimizations to BasicsTransformerLM in-place.

    Args:
        model: BasicsTransformerLM instance.
        attn_backend: 'sdpa' (PyTorch FlashAttention-2/cuDNN), 'triton' (our FA2 Triton kernel),
                      'pytorch_fa2' (our PyTorch FA2), or 'naive'.
        use_chunked_ce: Replace `model.lm_head` with `ChunkedLMHead` (preserving weights).
        ce_chunk_size: Token chunk size for chunked linear cross-entropy.
        activation_checkpointing: 'none', 'block' (every layer), or 'half' (every 2nd layer).
        compile_blocks: Compile individual TransformerBlock modules with `torch.compile`.
    """
    # 1. Replace einops Linear.forward with fast F.linear on all Linear layers
    for mod in model.modules():
        if type(mod) is Linear:
            mod.forward = partial(_fast_linear_forward, mod)

    # 2. Swap lm_head with ChunkedLMHead while keeping exact weights
    if use_chunked_ce and isinstance(model.lm_head, Linear):
        old_weight = model.lm_head.weight
        new_head = ChunkedLMHead(old_weight.shape[1], old_weight.shape[0], chunk_size=ce_chunk_size)
        new_head.weight = old_weight
        model.lm_head = new_head

    # 3. Patch CausalMultiHeadSelfAttention forward to use FlashAttention / SDPA without O(T^2) mask
    attn_fwd = _make_fast_attn_forward(attn_backend)
    for mod in model.modules():
        if isinstance(mod, CausalMultiHeadSelfAttention):
            mod.forward = partial(attn_fwd, mod)

    # 4. Optional torch.compile on each TransformerBlock
    if compile_blocks:
        for i in range(len(model.layers)):
            model.layers[i] = torch.compile(model.layers[i])

    # 5. Optional activation checkpointing on TransformerBlocks
    if activation_checkpointing in ("block", "half"):
        orig_forward = model.forward

        def checkpointed_forward(x: torch.Tensor) -> torch.Tensor:
            h = model.token_embeddings(x)
            for idx, layer in enumerate(model.layers):
                do_ckpt = (activation_checkpointing == "block") or (idx % 2 == 0)
                if do_ckpt and model.training and torch.is_grad_enabled():
                    h = checkpoint(layer, h, use_reentrant=False)
                else:
                    h = layer(h)
            h = model.ln_final(h)
            return model.lm_head(h)

        model._orig_forward = orig_forward
        model.forward = checkpointed_forward

    return model
