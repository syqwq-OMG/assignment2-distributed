"""Memory- and compute-efficient ops for distributed LLM training.

Includes:
- Sync-free Chunked Linear + Cross-Entropy (zero .item() / cudaStreamSynchronize stalls) with optional
  Gemma-2 logit softcap (`cap * tanh(z / cap)`) and Tensor Core BF16 backward matmuls.
- Fast FlashAttention / SDPA patching with optional QK-Norm, learnable attention scale, and attention output gate.
- Optional embedding weight tying (with unit-logit-scale init) and activation checkpointing.
"""

from __future__ import annotations

import math
from functools import partial

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from torch.utils.checkpoint import checkpoint

from cs336_basics.model import BasicsTransformerLM, CausalMultiHeadSelfAttention, Linear
from cs336_systems.flash_attention import FlashAttentionPyTorch, FlashAttentionTriton


def apply_logit_softcap(logits: torch.Tensor, softcap: float) -> torch.Tensor:
    """Apply Gemma-2 logit softcap `cap * tanh(z / cap)` when `softcap > 0`."""
    if softcap > 0.0:
        return softcap * torch.tanh(logits / softcap)
    return logits


class ChunkedLinearCrossEntropy(torch.autograd.Function):
    """Sync-free chunked LM-head projection + cross-entropy loss that never materializes full [B, T, V] logits."""

    @staticmethod
    def forward(
        ctx,
        hidden_states: torch.Tensor,
        weight: torch.Tensor,
        targets: torch.Tensor,
        chunk_size: int = 4096,
        ignore_index: int = -100,
        logit_softcap: float = 0.0,
    ) -> torch.Tensor:
        orig_shape = hidden_states.shape
        d_model = orig_shape[-1]
        h_2d = hidden_states.reshape(-1, d_model)
        t_1d = targets.reshape(-1)
        num_tokens = h_2d.shape[0]

        # Keep valid-token count on device to avoid per-chunk CPU-GPU sync stalls
        n_valid = (t_1d != ignore_index).sum().clamp(min=1)
        total_loss = torch.zeros((), device=hidden_states.device, dtype=torch.float32)

        for start in range(0, num_tokens, chunk_size):
            end = min(start + chunk_size, num_tokens)
            h_chunk = h_2d[start:end]
            t_chunk = t_1d[start:end]

            logits = torch.matmul(h_chunk, weight.t()).float()
            if logit_softcap > 0.0:
                logits = logit_softcap * torch.tanh(logits / logit_softcap)

            valid = t_chunk != ignore_index
            safe_t = t_chunk.clamp(min=0)
            lse = torch.logsumexp(logits, dim=-1)
            tgt = logits.gather(-1, safe_t.unsqueeze(-1)).squeeze(-1)
            total_loss = total_loss + ((lse - tgt) * valid).sum()

        mean_loss = total_loss / n_valid.float()

        ctx.save_for_backward(hidden_states, weight, targets, n_valid)
        ctx.chunk_size = chunk_size
        ctx.ignore_index = ignore_index
        ctx.logit_softcap = float(logit_softcap)
        return mean_loss

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        hidden_states, weight, targets, n_valid = ctx.saved_tensors
        chunk_size = ctx.chunk_size
        ignore_index = ctx.ignore_index
        logit_softcap = ctx.logit_softcap

        orig_shape = hidden_states.shape
        d_model = orig_shape[-1]
        h_2d = hidden_states.reshape(-1, d_model)
        t_1d = targets.reshape(-1)
        num_tokens = h_2d.shape[0]

        grad_h_2d = torch.empty_like(h_2d)
        grad_w_acc = torch.zeros(weight.shape, device=weight.device, dtype=torch.float32)
        scale = (grad_output.float() / n_valid.float()).to(torch.float32)
        compute_dtype = h_2d.dtype
        w_compute = weight.to(compute_dtype)

        for start in range(0, num_tokens, chunk_size):
            end = min(start + chunk_size, num_tokens)
            h_chunk = h_2d[start:end]
            t_chunk = t_1d[start:end]
            valid_mask = t_chunk != ignore_index

            logits = torch.matmul(h_chunk, w_compute.t()).float()
            if logit_softcap > 0.0:
                zt = torch.tanh(logits / logit_softcap)
                zc = logit_softcap * zt
                dzc = 1.0 - zt * zt
            else:
                zc = logits
                dzc = None

            probs = torch.softmax(zc, dim=-1)
            safe_targets = torch.where(valid_mask, t_chunk, torch.zeros_like(t_chunk))
            probs.scatter_add_(
                1,
                safe_targets.unsqueeze(1),
                torch.where(valid_mask, -1.0, 0.0).unsqueeze(1).to(probs.dtype),
            )
            if dzc is not None:
                probs.mul_(dzc)
            probs.mul_(valid_mask.unsqueeze(1).to(probs.dtype))
            probs.mul_(scale)

            d_logits = probs.to(compute_dtype)
            grad_h_2d[start:end] = torch.matmul(d_logits, w_compute)
            # Compute dW matmul in Tensor Core compute_dtype, accumulate in FP32
            grad_w_acc.add_(torch.matmul(d_logits.t(), h_chunk).float())

        return grad_h_2d.reshape(orig_shape), grad_w_acc.to(weight.dtype), None, None, None, None


class ChunkedLMHead(Linear):
    """Drop-in subclass of cs336_basics.model.Linear that fuses LM-head + cross-entropy when targets are given.

    Because it inherits from `cs336_basics.model.Linear`, it is automatically discovered and sharded by FSDP!
    """

    def __init__(self, d_in: int, d_out: int, chunk_size: int = 4096, logit_softcap: float = 0.0):
        super().__init__(d_in, d_out)
        self.chunk_size = chunk_size
        self.logit_softcap = float(logit_softcap)
        self._targets: torch.Tensor | None = None

    def set_targets(self, targets: torch.Tensor | None) -> None:
        self._targets = targets

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self._targets is not None:
            targets = self._targets
            self._targets = None
            return ChunkedLinearCrossEntropy.apply(
                x, self.weight, targets, self.chunk_size, -100, self.logit_softcap
            )
        logits = F.linear(x, self.weight)
        return apply_logit_softcap(logits, self.logit_softcap)


def _rms_norm_last(t: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Parameter-free RMSNorm over the last dimension (head_dim) for QK-Norm."""
    return t * torch.rsqrt(t.float().pow(2).mean(dim=-1, keepdim=True) + eps).to(t.dtype)


def _fast_linear_forward(self: Linear, x: torch.Tensor) -> torch.Tensor:
    """Replace einops.einsum Linear forward with cuBLAS F.linear for better speed and torch.compile fusion."""
    return F.linear(x, self.weight)


def _make_fast_attn_forward(attn_backend: str, qk_norm: bool = False):
    """Create an optimized CausalMultiHeadSelfAttention.forward that avoids O(T^2) mask allocation."""

    def fast_attn_forward(
        self: CausalMultiHeadSelfAttention, x: torch.Tensor, token_positions: torch.Tensor | None = None
    ):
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

        if qk_norm:
            Q = _rms_norm_last(Q)
            K = _rms_norm_last(K)

        attn_scale = getattr(self, "_attn_scale", None)
        sdpa_scale = None
        if attn_scale is not None:
            Q = Q * attn_scale.to(Q.dtype)
            sdpa_scale = 1.0

        if attn_backend == "sdpa":
            attn_output = F.scaled_dot_product_attention(Q, K, V, is_causal=True, scale=sdpa_scale)
        elif attn_backend == "triton":
            if attn_scale is not None:
                # FlashAttentionTriton internally scales by 1/sqrt(d_k), so pre-multiply by sqrt(d_k)
                Q = Q * math.sqrt(self.d_k)
            attn_output = FlashAttentionTriton.apply(Q, K, V, True)
        elif attn_backend == "pytorch_fa2":
            if attn_scale is not None:
                Q = Q * math.sqrt(self.d_k)
            attn_output = FlashAttentionPyTorch.apply(Q, K, V, True)
        else:
            scale = 1.0 if sdpa_scale == 1.0 else (1.0 / math.sqrt(self.d_k))
            scores = torch.matmul(Q, K.transpose(-2, -1)) * scale
            mask = torch.tril(torch.ones((sequence_length, sequence_length), device=x.device, dtype=torch.bool))
            scores = scores.masked_fill(~mask, float("-inf"))
            attn_weights = torch.softmax(scores.float(), dim=-1).to(Q.dtype)
            attn_output = torch.matmul(attn_weights, V)

        attn_gate = getattr(self, "_attn_gate", None)
        if attn_gate is not None:
            # Per-head context-dependent output gate (init sigmoid(0)=0.5 -> 2*sigmoid(0)=1.0 identity)
            g = 2.0 * torch.sigmoid(F.linear(x, attn_gate.weight))  # (..., seq, num_heads)
            g = rearrange(g, "... seq heads -> ... heads seq 1")
            attn_output = attn_output * g.to(attn_output.dtype)

        attn_output = rearrange(attn_output, "... heads seq d_v -> ... seq (heads d_v)").contiguous()
        return self.output_proj(attn_output)

    return fast_attn_forward


def optimize_transformer_lm(
    model: BasicsTransformerLM,
    attn_backend: str = "sdpa",
    use_chunked_ce: bool = True,
    ce_chunk_size: int = 4096,
    logit_softcap: float = 0.0,
    qk_norm: bool = False,
    attn_gate: bool = False,
    attn_scale: bool = False,
    tie_embeddings: bool = False,
    zero_init_residual: bool = False,
    activation_checkpointing: str = "none",
    compile_blocks: bool = False,
) -> BasicsTransformerLM:
    """Apply leaderboard-inspired memory, speed, and convergence optimizations to BasicsTransformerLM in-place.

    Args:
        model: BasicsTransformerLM instance.
        attn_backend: 'sdpa' (PyTorch FlashAttention-2/cuDNN), 'triton' (our FA2 Triton kernel),
                      'pytorch_fa2' (our PyTorch FA2), or 'naive'.
        use_chunked_ce: Replace `model.lm_head` with `ChunkedLMHead` (preserving weights).
        ce_chunk_size: Token chunk size for chunked linear cross-entropy.
        logit_softcap: Final logit softcap `cap * tanh(z / cap)` (0.0 disables).
        qk_norm: Apply parameter-free RMSNorm to Q and K before attention (stabilizes high LR / Muon).
        attn_gate: Add per-head context-dependent output gate (`2 * sigmoid(W_g x)`, zero-init -> identity).
        attn_scale: Add learnable scalar attention scale (pairs well with QK-Norm).
        tie_embeddings: Share `token_embeddings.weight` and `lm_head.weight` with unit-scale init.
        zero_init_residual: Zero-init residual-writing projections (`output_proj`, `ffn.w2`) when untied.
        activation_checkpointing: 'none', 'block' (every layer), or 'half' (every 2nd layer).
        compile_blocks: Compile individual TransformerBlock modules with `torch.compile`.
    """
    # 1. Replace einops Linear.forward with fast F.linear on all Linear layers
    for mod in model.modules():
        if type(mod) is Linear:
            mod.forward = partial(_fast_linear_forward, mod)

    # 2. Optional embedding weight tying (must happen BEFORE swapping lm_head so both share the exact Parameter)
    if tie_embeddings:
        model.lm_head.weight = model.token_embeddings.weight
        d = model.token_embeddings.weight.shape[1]
        std = d**-0.5
        with torch.no_grad():
            nn.init.trunc_normal_(model.token_embeddings.weight, mean=0.0, std=std, a=-3.0 * std, b=3.0 * std)

    # 3. Swap lm_head with ChunkedLMHead while keeping exact weight Parameter (preserving tying if enabled)
    if use_chunked_ce and isinstance(model.lm_head, Linear):
        old_weight = model.lm_head.weight
        new_head = ChunkedLMHead(
            old_weight.shape[1],
            old_weight.shape[0],
            chunk_size=ce_chunk_size,
            logit_softcap=logit_softcap,
        )
        new_head.weight = old_weight
        model.lm_head = new_head

    # 4. Patch CausalMultiHeadSelfAttention forward with FlashAttention / SDPA + optional QK-Norm / gate / scale
    attn_fwd = _make_fast_attn_forward(attn_backend, qk_norm=qk_norm)
    for mod in model.modules():
        if isinstance(mod, CausalMultiHeadSelfAttention):
            device = mod.q_proj.weight.device
            dtype = mod.q_proj.weight.dtype
            if attn_gate:
                gate = Linear(mod.d_model, mod.num_heads).to(device=device, dtype=dtype)
                with torch.no_grad():
                    gate.weight.zero_()
                gate.forward = partial(_fast_linear_forward, gate)
                mod._attn_gate = gate
            if attn_scale:
                init_scale = 0.1 if qk_norm else (mod.d_k**-0.5)
                mod._attn_scale = nn.Parameter(torch.tensor(init_scale, device=device, dtype=dtype))
            mod.forward = partial(attn_fwd, mod)

    # 5. Optional zero-init of residual-writing output projections (only when embeddings are untied)
    if zero_init_residual and not tie_embeddings:
        with torch.no_grad():
            for layer in model.layers:
                if hasattr(layer, "attn") and hasattr(layer.attn, "output_proj"):
                    layer.attn.output_proj.weight.zero_()
                if hasattr(layer, "ffn") and hasattr(layer.ffn, "w2"):
                    layer.ffn.w2.weight.zero_()
            nn.init.trunc_normal_(model.lm_head.weight, mean=0.0, std=0.005, a=-0.015, b=0.015)

    # 6. Optional torch.compile on each TransformerBlock
    if compile_blocks:
        for i in range(len(model.layers)):
            model.layers[i] = torch.compile(model.layers[i])

    # 7. Optional activation checkpointing on TransformerBlocks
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
