"""FlashAttention-2 implementations in pure PyTorch and Triton (forward + 2-pass backward)."""

from __future__ import annotations

import math

import torch

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except ImportError:
    triton = None
    tl = None
    HAS_TRITON = False


def _flash_backward_pytorch(
    Q: torch.Tensor,
    K: torch.Tensor,
    V: torch.Tensor,
    out: torch.Tensor,
    dO: torch.Tensor,
    L: torch.Tensor,
    is_causal: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Recomputed FlashAttention-2 backward pass in PyTorch (Eq. 13-19)."""
    orig_dtype = Q.dtype
    q = Q.float()
    k = K.float()
    v = V.float()
    o = out.float()
    do = dO.float()
    lse = L.float()

    n_q = q.shape[-2]
    n_k = k.shape[-2]
    d = q.shape[-1]
    scale = 1.0 / math.sqrt(d)

    D = torch.sum(o * do, dim=-1, keepdim=True)  # (..., N_q, 1)
    S = torch.matmul(q, k.transpose(-2, -1)) * scale  # (..., N_q, N_k)
    if is_causal:
        q_idx = torch.arange(n_q, device=q.device)[:, None]
        k_idx = torch.arange(n_k, device=q.device)[None, :]
        S = torch.where(q_idx >= k_idx, S, S - 1e6)

    P = torch.exp(S - lse.unsqueeze(-1))  # (..., N_q, N_k)
    if is_causal:
        P = torch.where(q_idx >= k_idx, P, torch.zeros_like(P))

    dV = torch.matmul(P.transpose(-2, -1), do)
    dP = torch.matmul(do, v.transpose(-2, -1))
    dS = P * (dP - D)
    dQ = torch.matmul(dS, k) * scale
    dK = torch.matmul(dS.transpose(-2, -1), q) * scale

    return dQ.to(orig_dtype), dK.to(orig_dtype), dV.to(orig_dtype)


class FlashAttentionPyTorch(torch.autograd.Function):
    """Pure PyTorch tiled FlashAttention-2 (Algorithm 1 forward + recomputed backward)."""

    @staticmethod
    def forward(
        ctx,
        Q: torch.Tensor,
        K: torch.Tensor,
        V: torch.Tensor,
        is_causal: bool = False,
    ) -> torch.Tensor:
        orig_dtype = Q.dtype
        q_shape = Q.shape
        n_q, d = q_shape[-2], q_shape[-1]
        n_k = K.shape[-2]
        scale = 1.0 / math.sqrt(d)

        # Flatten leading batch/head dimensions to 3D for tiled computation
        Q_3d = Q.reshape(-1, n_q, d).float()
        K_3d = K.reshape(-1, n_k, d).float()
        V_3d = V.reshape(-1, n_k, d).float()
        B = Q_3d.shape[0]

        B_q = min(32, n_q) if n_q < 32 else 32
        B_k = min(32, n_k) if n_k < 32 else 32
        # Ensure tile sizes are at least 16 when dimensions >= 16
        if n_q >= 16:
            B_q = max(16, B_q)
        if n_k >= 16:
            B_k = max(16, B_k)

        O_3d = torch.empty((B, n_q, d), device=Q.device, dtype=torch.float32)
        L_2d = torch.empty((B, n_q), device=Q.device, dtype=torch.float32)

        for q_start in range(0, n_q, B_q):
            q_end = min(q_start + B_q, n_q)
            Q_i = Q_3d[:, q_start:q_end, :]  # (B, bq, d)
            bq = q_end - q_start

            O_i = torch.zeros((B, bq, d), device=Q.device, dtype=torch.float32)
            l_i = torch.zeros((B, bq), device=Q.device, dtype=torch.float32)
            m_i = torch.full((B, bq), float("-inf"), device=Q.device, dtype=torch.float32)

            k_limit = min(n_k, q_end) if is_causal else n_k
            for k_start in range(0, k_limit, B_k):
                k_end = min(k_start + B_k, n_k)
                K_j = K_3d[:, k_start:k_end, :]  # (B, bk, d)
                V_j = V_3d[:, k_start:k_end, :]  # (B, bk, d)

                S_ij = torch.matmul(Q_i, K_j.transpose(-2, -1)) * scale  # (B, bq, bk)

                if is_causal and k_end > q_start:
                    q_idx = torch.arange(q_start, q_end, device=Q.device)[:, None]
                    k_idx = torch.arange(k_start, k_end, device=Q.device)[None, :]
                    S_ij = torch.where(q_idx >= k_idx, S_ij, S_ij - 1e6)

                tile_max = S_ij.max(dim=-1).values
                m_new = torch.maximum(m_i, tile_max)
                alpha = torch.exp(m_i - m_new)
                P_tilde = torch.exp(S_ij - m_new.unsqueeze(-1))

                l_i = alpha * l_i + P_tilde.sum(dim=-1)
                O_i = alpha.unsqueeze(-1) * O_i + torch.matmul(P_tilde, V_j)
                m_i = m_new

            O_3d[:, q_start:q_end, :] = O_i / l_i.unsqueeze(-1)
            L_2d[:, q_start:q_end] = m_i + torch.log(l_i)

        out = O_3d.reshape(q_shape).to(orig_dtype)
        L = L_2d.reshape(q_shape[:-1])

        ctx.save_for_backward(L, Q, K, V, out)
        ctx.is_causal = is_causal
        return out

    @staticmethod
    def backward(ctx, dO: torch.Tensor):
        L, Q, K, V, out = ctx.saved_tensors
        dQ, dK, dV = _flash_backward_pytorch(Q, K, V, out, dO, L, is_causal=ctx.is_causal)
        return dQ, dK, dV, None


if HAS_TRITON:

    @triton.jit
    def flash_fwd_kernel(
        Q_ptr,
        K_ptr,
        V_ptr,
        O_ptr,
        L_ptr,
        stride_qb,
        stride_qq,
        stride_qd,
        stride_kb,
        stride_kk,
        stride_kd,
        stride_vb,
        stride_vk,
        stride_vd,
        stride_ob,
        stride_oq,
        stride_od,
        stride_lb,
        stride_lq,
        N_QUERIES,
        N_KEYS,
        scale,
        D: tl.constexpr,
        Q_TILE_SIZE: tl.constexpr,
        K_TILE_SIZE: tl.constexpr,
        is_causal: tl.constexpr,
    ):
        query_tile_index = tl.program_id(0)
        batch_index = tl.program_id(1)

        Q_block_ptr = tl.make_block_ptr(
            Q_ptr + batch_index * stride_qb,
            shape=(N_QUERIES, D),
            strides=(stride_qq, stride_qd),
            offsets=(query_tile_index * Q_TILE_SIZE, 0),
            block_shape=(Q_TILE_SIZE, D),
            order=(1, 0),
        )
        K_block_ptr = tl.make_block_ptr(
            K_ptr + batch_index * stride_kb,
            shape=(N_KEYS, D),
            strides=(stride_kk, stride_kd),
            offsets=(0, 0),
            block_shape=(K_TILE_SIZE, D),
            order=(1, 0),
        )
        V_block_ptr = tl.make_block_ptr(
            V_ptr + batch_index * stride_vb,
            shape=(N_KEYS, D),
            strides=(stride_vk, stride_vd),
            offsets=(0, 0),
            block_shape=(K_TILE_SIZE, D),
            order=(1, 0),
        )
        O_block_ptr = tl.make_block_ptr(
            O_ptr + batch_index * stride_ob,
            shape=(N_QUERIES, D),
            strides=(stride_oq, stride_od),
            offsets=(query_tile_index * Q_TILE_SIZE, 0),
            block_shape=(Q_TILE_SIZE, D),
            order=(1, 0),
        )
        L_block_ptr = tl.make_block_ptr(
            L_ptr + batch_index * stride_lb,
            shape=(N_QUERIES,),
            strides=(stride_lq,),
            offsets=(query_tile_index * Q_TILE_SIZE,),
            block_shape=(Q_TILE_SIZE,),
            order=(0,),
        )

        Q_i = tl.load(Q_block_ptr, boundary_check=(0, 1), padding_option="zero")
        v_dtype = V_block_ptr.type.element_ty

        O_i = tl.zeros((Q_TILE_SIZE, D), dtype=tl.float32)
        l_i = tl.zeros((Q_TILE_SIZE,), dtype=tl.float32)
        m_i = tl.full((Q_TILE_SIZE,), float("-inf"), dtype=tl.float32)

        q_start = query_tile_index * Q_TILE_SIZE
        q_offs = q_start + tl.arange(0, Q_TILE_SIZE)

        total_k_tiles = tl.cdiv(N_KEYS, K_TILE_SIZE)
        if is_causal:
            # Split into strictly unmasked tiles and diagonal tiles, skipping strictly masked tiles
            num_unmasked_tiles = tl.minimum(q_start // K_TILE_SIZE, total_k_tiles)
            num_active_tiles = tl.minimum(tl.cdiv(q_start + Q_TILE_SIZE, K_TILE_SIZE), total_k_tiles)
        else:
            num_unmasked_tiles = total_k_tiles
            num_active_tiles = total_k_tiles

        # Phase 1: Unmasked key tiles (no index comparison needed)
        for _ in range(0, num_unmasked_tiles):
            K_j = tl.load(K_block_ptr, boundary_check=(0, 1), padding_option="zero")
            V_j = tl.load(V_block_ptr, boundary_check=(0, 1), padding_option="zero")

            S_ij = tl.dot(Q_i, tl.trans(K_j)) * scale
            m_new = tl.maximum(m_i, tl.max(S_ij, axis=1))
            alpha = tl.exp(m_i - m_new)
            P_tilde = tl.exp(S_ij - m_new[:, None])

            l_i = alpha * l_i + tl.sum(P_tilde, axis=1)
            O_i = O_i * alpha[:, None]
            O_i = tl.dot(P_tilde.to(v_dtype), V_j, acc=O_i)
            m_i = m_new

            K_block_ptr = K_block_ptr.advance((K_TILE_SIZE, 0))
            V_block_ptr = V_block_ptr.advance((K_TILE_SIZE, 0))

        # Phase 2: Diagonal key tiles requiring causal mask comparison
        if is_causal:
            for tile_idx in range(num_unmasked_tiles, num_active_tiles):
                K_j = tl.load(K_block_ptr, boundary_check=(0, 1), padding_option="zero")
                V_j = tl.load(V_block_ptr, boundary_check=(0, 1), padding_option="zero")

                S_ij = tl.dot(Q_i, tl.trans(K_j)) * scale
                k_offs = tile_idx * K_TILE_SIZE + tl.arange(0, K_TILE_SIZE)
                causal_mask = q_offs[:, None] >= k_offs[None, :]
                S_ij = tl.where(causal_mask, S_ij, S_ij - 1e6)

                m_new = tl.maximum(m_i, tl.max(S_ij, axis=1))
                alpha = tl.exp(m_i - m_new)
                P_tilde = tl.exp(S_ij - m_new[:, None])

                l_i = alpha * l_i + tl.sum(P_tilde, axis=1)
                O_i = O_i * alpha[:, None]
                O_i = tl.dot(P_tilde.to(v_dtype), V_j, acc=O_i)
                m_i = m_new

                K_block_ptr = K_block_ptr.advance((K_TILE_SIZE, 0))
                V_block_ptr = V_block_ptr.advance((K_TILE_SIZE, 0))

        O_i = O_i / l_i[:, None]
        L_i = m_i + tl.log(l_i)

        tl.store(O_block_ptr, O_i.to(O_block_ptr.type.element_ty), boundary_check=(0, 1))
        tl.store(L_block_ptr, L_i, boundary_check=(0,))

    @triton.jit
    def flash_bwd_dkdv_kernel(
        Q_ptr,
        K_ptr,
        V_ptr,
        dO_ptr,
        L_ptr,
        D_ptr,
        dK_ptr,
        dV_ptr,
        stride_qb,
        stride_qq,
        stride_qd,
        stride_kb,
        stride_kk,
        stride_kd,
        stride_vb,
        stride_vk,
        stride_vd,
        stride_dob,
        stride_doq,
        stride_dod,
        stride_lb,
        stride_lq,
        stride_db,
        stride_dq,
        stride_dkb,
        stride_dkk,
        stride_dkd,
        stride_dvb,
        stride_dvk,
        stride_dvd,
        N_QUERIES,
        N_KEYS,
        scale,
        D: tl.constexpr,
        Q_TILE_SIZE: tl.constexpr,
        K_TILE_SIZE: tl.constexpr,
        is_causal: tl.constexpr,
    ):
        """Pass 1 of atomic-free FlashAttention-2 backward (Algorithm 2): computes dK and dV."""
        k_tile_index = tl.program_id(0)
        batch_index = tl.program_id(1)

        k_start = k_tile_index * K_TILE_SIZE
        k_offs = k_start + tl.arange(0, K_TILE_SIZE)

        K_block_ptr = tl.make_block_ptr(
            K_ptr + batch_index * stride_kb,
            shape=(N_KEYS, D),
            strides=(stride_kk, stride_kd),
            offsets=(k_start, 0),
            block_shape=(K_TILE_SIZE, D),
            order=(1, 0),
        )
        V_block_ptr = tl.make_block_ptr(
            V_ptr + batch_index * stride_vb,
            shape=(N_KEYS, D),
            strides=(stride_vk, stride_vd),
            offsets=(k_start, 0),
            block_shape=(K_TILE_SIZE, D),
            order=(1, 0),
        )
        dK_block_ptr = tl.make_block_ptr(
            dK_ptr + batch_index * stride_dkb,
            shape=(N_KEYS, D),
            strides=(stride_dkk, stride_dkd),
            offsets=(k_start, 0),
            block_shape=(K_TILE_SIZE, D),
            order=(1, 0),
        )
        dV_block_ptr = tl.make_block_ptr(
            dV_ptr + batch_index * stride_dvb,
            shape=(N_KEYS, D),
            strides=(stride_dvk, stride_dvd),
            offsets=(k_start, 0),
            block_shape=(K_TILE_SIZE, D),
            order=(1, 0),
        )

        K_j = tl.load(K_block_ptr, boundary_check=(0, 1), padding_option="zero")
        V_j = tl.load(V_block_ptr, boundary_check=(0, 1), padding_option="zero")
        compute_dtype = Q_ptr.dtype.element_ty

        dK_j = tl.zeros((K_TILE_SIZE, D), dtype=tl.float32)
        dV_j = tl.zeros((K_TILE_SIZE, D), dtype=tl.float32)

        total_q_tiles = tl.cdiv(N_QUERIES, Q_TILE_SIZE)
        start_q_tile = (k_start // Q_TILE_SIZE) if is_causal else 0

        Q_block_ptr = tl.make_block_ptr(
            Q_ptr + batch_index * stride_qb,
            shape=(N_QUERIES, D),
            strides=(stride_qq, stride_qd),
            offsets=(start_q_tile * Q_TILE_SIZE, 0),
            block_shape=(Q_TILE_SIZE, D),
            order=(1, 0),
        )
        dO_block_ptr = tl.make_block_ptr(
            dO_ptr + batch_index * stride_dob,
            shape=(N_QUERIES, D),
            strides=(stride_doq, stride_dod),
            offsets=(start_q_tile * Q_TILE_SIZE, 0),
            block_shape=(Q_TILE_SIZE, D),
            order=(1, 0),
        )
        L_block_ptr = tl.make_block_ptr(
            L_ptr + batch_index * stride_lb,
            shape=(N_QUERIES,),
            strides=(stride_lq,),
            offsets=(start_q_tile * Q_TILE_SIZE,),
            block_shape=(Q_TILE_SIZE,),
            order=(0,),
        )
        D_block_ptr = tl.make_block_ptr(
            D_ptr + batch_index * stride_db,
            shape=(N_QUERIES,),
            strides=(stride_dq,),
            offsets=(start_q_tile * Q_TILE_SIZE,),
            block_shape=(Q_TILE_SIZE,),
            order=(0,),
        )

        for q_tile_idx in range(start_q_tile, total_q_tiles):
            Q_i = tl.load(Q_block_ptr, boundary_check=(0, 1), padding_option="zero")
            dO_i = tl.load(dO_block_ptr, boundary_check=(0, 1), padding_option="zero")
            L_i = tl.load(L_block_ptr, boundary_check=(0,), padding_option="zero")
            D_i = tl.load(D_block_ptr, boundary_check=(0,), padding_option="zero")

            S_ij = tl.dot(Q_i, tl.trans(K_j)) * scale
            if is_causal:
                q_offs = q_tile_idx * Q_TILE_SIZE + tl.arange(0, Q_TILE_SIZE)
                causal_mask = q_offs[:, None] >= k_offs[None, :]
                P_ij = tl.where(causal_mask, tl.exp(S_ij - L_i[:, None]), 0.0)
            else:
                P_ij = tl.exp(S_ij - L_i[:, None])

            dV_j = tl.dot(tl.trans(P_ij.to(compute_dtype)), dO_i, acc=dV_j)
            dP_ij = tl.dot(dO_i, tl.trans(V_j))
            dS_ij = P_ij * (dP_ij - D_i[:, None]) * scale
            dK_j = tl.dot(tl.trans(dS_ij.to(compute_dtype)), Q_i, acc=dK_j)

            Q_block_ptr = Q_block_ptr.advance((Q_TILE_SIZE, 0))
            dO_block_ptr = dO_block_ptr.advance((Q_TILE_SIZE, 0))
            L_block_ptr = L_block_ptr.advance((Q_TILE_SIZE,))
            D_block_ptr = D_block_ptr.advance((Q_TILE_SIZE,))

        tl.store(dK_block_ptr, dK_j.to(dK_block_ptr.type.element_ty), boundary_check=(0, 1))
        tl.store(dV_block_ptr, dV_j.to(dV_block_ptr.type.element_ty), boundary_check=(0, 1))

    @triton.jit
    def flash_bwd_dq_kernel(
        Q_ptr,
        K_ptr,
        V_ptr,
        dO_ptr,
        L_ptr,
        D_ptr,
        dQ_ptr,
        stride_qb,
        stride_qq,
        stride_qd,
        stride_kb,
        stride_kk,
        stride_kd,
        stride_vb,
        stride_vk,
        stride_vd,
        stride_dob,
        stride_doq,
        stride_dod,
        stride_lb,
        stride_lq,
        stride_db,
        stride_dq,
        stride_dqb,
        stride_dqq,
        stride_dqd,
        N_QUERIES,
        N_KEYS,
        scale,
        D: tl.constexpr,
        Q_TILE_SIZE: tl.constexpr,
        K_TILE_SIZE: tl.constexpr,
        is_causal: tl.constexpr,
    ):
        """Pass 2 of atomic-free FlashAttention-2 backward (Algorithm 2): computes dQ."""
        q_tile_index = tl.program_id(0)
        batch_index = tl.program_id(1)

        q_start = q_tile_index * Q_TILE_SIZE
        q_offs = q_start + tl.arange(0, Q_TILE_SIZE)

        Q_block_ptr = tl.make_block_ptr(
            Q_ptr + batch_index * stride_qb,
            shape=(N_QUERIES, D),
            strides=(stride_qq, stride_qd),
            offsets=(q_start, 0),
            block_shape=(Q_TILE_SIZE, D),
            order=(1, 0),
        )
        dO_block_ptr = tl.make_block_ptr(
            dO_ptr + batch_index * stride_dob,
            shape=(N_QUERIES, D),
            strides=(stride_doq, stride_dod),
            offsets=(q_start, 0),
            block_shape=(Q_TILE_SIZE, D),
            order=(1, 0),
        )
        L_block_ptr = tl.make_block_ptr(
            L_ptr + batch_index * stride_lb,
            shape=(N_QUERIES,),
            strides=(stride_lq,),
            offsets=(q_start,),
            block_shape=(Q_TILE_SIZE,),
            order=(0,),
        )
        D_block_ptr = tl.make_block_ptr(
            D_ptr + batch_index * stride_db,
            shape=(N_QUERIES,),
            strides=(stride_dq,),
            offsets=(q_start,),
            block_shape=(Q_TILE_SIZE,),
            order=(0,),
        )
        dQ_block_ptr = tl.make_block_ptr(
            dQ_ptr + batch_index * stride_dqb,
            shape=(N_QUERIES, D),
            strides=(stride_dqq, stride_dqd),
            offsets=(q_start, 0),
            block_shape=(Q_TILE_SIZE, D),
            order=(1, 0),
        )
        K_block_ptr = tl.make_block_ptr(
            K_ptr + batch_index * stride_kb,
            shape=(N_KEYS, D),
            strides=(stride_kk, stride_kd),
            offsets=(0, 0),
            block_shape=(K_TILE_SIZE, D),
            order=(1, 0),
        )
        V_block_ptr = tl.make_block_ptr(
            V_ptr + batch_index * stride_vb,
            shape=(N_KEYS, D),
            strides=(stride_vk, stride_vd),
            offsets=(0, 0),
            block_shape=(K_TILE_SIZE, D),
            order=(1, 0),
        )

        Q_i = tl.load(Q_block_ptr, boundary_check=(0, 1), padding_option="zero")
        dO_i = tl.load(dO_block_ptr, boundary_check=(0, 1), padding_option="zero")
        L_i = tl.load(L_block_ptr, boundary_check=(0,), padding_option="zero")
        D_i = tl.load(D_block_ptr, boundary_check=(0,), padding_option="zero")
        compute_dtype = K_ptr.dtype.element_ty

        dQ_i = tl.zeros((Q_TILE_SIZE, D), dtype=tl.float32)

        total_k_tiles = tl.cdiv(N_KEYS, K_TILE_SIZE)
        if is_causal:
            num_unmasked_tiles = tl.minimum(q_start // K_TILE_SIZE, total_k_tiles)
            num_active_tiles = tl.minimum(tl.cdiv(q_start + Q_TILE_SIZE, K_TILE_SIZE), total_k_tiles)
        else:
            num_unmasked_tiles = total_k_tiles
            num_active_tiles = total_k_tiles

        for _ in range(0, num_unmasked_tiles):
            K_j = tl.load(K_block_ptr, boundary_check=(0, 1), padding_option="zero")
            V_j = tl.load(V_block_ptr, boundary_check=(0, 1), padding_option="zero")

            S_ij = tl.dot(Q_i, tl.trans(K_j)) * scale
            P_ij = tl.exp(S_ij - L_i[:, None])
            dP_ij = tl.dot(dO_i, tl.trans(V_j))
            dS_ij = P_ij * (dP_ij - D_i[:, None]) * scale
            dQ_i = tl.dot(dS_ij.to(compute_dtype), K_j, acc=dQ_i)

            K_block_ptr = K_block_ptr.advance((K_TILE_SIZE, 0))
            V_block_ptr = V_block_ptr.advance((K_TILE_SIZE, 0))

        if is_causal:
            for k_tile_idx in range(num_unmasked_tiles, num_active_tiles):
                K_j = tl.load(K_block_ptr, boundary_check=(0, 1), padding_option="zero")
                V_j = tl.load(V_block_ptr, boundary_check=(0, 1), padding_option="zero")

                S_ij = tl.dot(Q_i, tl.trans(K_j)) * scale
                k_offs = k_tile_idx * K_TILE_SIZE + tl.arange(0, K_TILE_SIZE)
                causal_mask = q_offs[:, None] >= k_offs[None, :]
                P_ij = tl.where(causal_mask, tl.exp(S_ij - L_i[:, None]), 0.0)
                dP_ij = tl.dot(dO_i, tl.trans(V_j))
                dS_ij = P_ij * (dP_ij - D_i[:, None]) * scale
                dQ_i = tl.dot(dS_ij.to(compute_dtype), K_j, acc=dQ_i)

                K_block_ptr = K_block_ptr.advance((K_TILE_SIZE, 0))
                V_block_ptr = V_block_ptr.advance((K_TILE_SIZE, 0))

        tl.store(dQ_block_ptr, dQ_i.to(dQ_block_ptr.type.element_ty), boundary_check=(0, 1))


def _select_tile_sizes(n_q: int, n_k: int, d: int, dtype: torch.dtype) -> tuple[int, int]:
    """Choose SRAM-friendly tile sizes based on head dimension and dtype."""
    if d >= 256:
        q_tile, k_tile = 32, 32
    elif d >= 128:
        q_tile, k_tile = (64, 64) if dtype in (torch.float16, torch.bfloat16) else (32, 32)
    else:
        q_tile, k_tile = (64, 64) if dtype in (torch.float16, torch.bfloat16) else (64, 32)
    q_tile = min(q_tile, max(16, triton.next_power_of_2(n_q)))
    k_tile = min(k_tile, max(16, triton.next_power_of_2(n_k)))
    return q_tile, k_tile


class FlashAttentionTriton(torch.autograd.Function):
    """Triton FlashAttention-2 with causal early-exit forward and 2-pass atomic-free backward."""

    @staticmethod
    def forward(
        ctx,
        Q: torch.Tensor,
        K: torch.Tensor,
        V: torch.Tensor,
        is_causal: bool = False,
    ) -> torch.Tensor:
        if not HAS_TRITON or not Q.is_cuda:
            return FlashAttentionPyTorch.forward(ctx, Q, K, V, is_causal)

        q_shape = Q.shape
        n_q, d = q_shape[-2], q_shape[-1]
        n_k = K.shape[-2]
        scale = 1.0 / math.sqrt(d)

        Q_3d = Q.reshape(-1, n_q, d).contiguous()
        K_3d = K.reshape(-1, n_k, d).contiguous()
        V_3d = V.reshape(-1, n_k, d).contiguous()
        B = Q_3d.shape[0]

        O_3d = torch.empty_like(Q_3d)
        L_2d = torch.empty((B, n_q), device=Q.device, dtype=torch.float32)

        q_tile, k_tile = _select_tile_sizes(n_q, n_k, d, Q.dtype)
        grid = (triton.cdiv(n_q, q_tile), B)

        flash_fwd_kernel[grid](
            Q_3d,
            K_3d,
            V_3d,
            O_3d,
            L_2d,
            Q_3d.stride(0),
            Q_3d.stride(1),
            Q_3d.stride(2),
            K_3d.stride(0),
            K_3d.stride(1),
            K_3d.stride(2),
            V_3d.stride(0),
            V_3d.stride(1),
            V_3d.stride(2),
            O_3d.stride(0),
            O_3d.stride(1),
            O_3d.stride(2),
            L_2d.stride(0),
            L_2d.stride(1),
            N_QUERIES=n_q,
            N_KEYS=n_k,
            scale=scale,
            D=d,
            Q_TILE_SIZE=q_tile,
            K_TILE_SIZE=k_tile,
            is_causal=is_causal,
        )

        out = O_3d.reshape(q_shape)
        L = L_2d.reshape(q_shape[:-1])

        ctx.save_for_backward(L, Q, K, V, out)
        ctx.is_causal = is_causal
        return out

    @staticmethod
    def backward(ctx, dO: torch.Tensor):
        L, Q, K, V, out = ctx.saved_tensors
        is_causal = ctx.is_causal

        if not HAS_TRITON or not Q.is_cuda:
            dQ, dK, dV = _flash_backward_pytorch(Q, K, V, out, dO, L, is_causal=is_causal)
            return dQ, dK, dV, None

        q_shape = Q.shape
        k_shape = K.shape
        n_q, d = q_shape[-2], q_shape[-1]
        n_k = k_shape[-2]
        scale = 1.0 / math.sqrt(d)

        Q_3d = Q.reshape(-1, n_q, d).contiguous()
        K_3d = K.reshape(-1, n_k, d).contiguous()
        V_3d = V.reshape(-1, n_k, d).contiguous()
        O_3d = out.reshape(-1, n_q, d).contiguous()
        dO_3d = dO.reshape(-1, n_q, d).contiguous()
        L_2d = L.reshape(-1, n_q).contiguous()
        B = Q_3d.shape[0]

        D_2d = torch.sum(O_3d.float() * dO_3d.float(), dim=-1).contiguous()
        dQ_3d = torch.empty_like(Q_3d)
        dK_3d = torch.empty_like(K_3d)
        dV_3d = torch.empty_like(V_3d)

        q_tile, k_tile = _select_tile_sizes(n_q, n_k, d, Q.dtype)
        # Backward uses more registers per block; cap tile sizes to avoid spills
        bwd_q_tile = min(q_tile, 32 if d >= 128 else 64)
        bwd_k_tile = min(k_tile, 32 if d >= 128 else 64)

        flash_bwd_dkdv_kernel[(triton.cdiv(n_k, bwd_k_tile), B)](
            Q_3d,
            K_3d,
            V_3d,
            dO_3d,
            L_2d,
            D_2d,
            dK_3d,
            dV_3d,
            Q_3d.stride(0),
            Q_3d.stride(1),
            Q_3d.stride(2),
            K_3d.stride(0),
            K_3d.stride(1),
            K_3d.stride(2),
            V_3d.stride(0),
            V_3d.stride(1),
            V_3d.stride(2),
            dO_3d.stride(0),
            dO_3d.stride(1),
            dO_3d.stride(2),
            L_2d.stride(0),
            L_2d.stride(1),
            D_2d.stride(0),
            D_2d.stride(1),
            dK_3d.stride(0),
            dK_3d.stride(1),
            dK_3d.stride(2),
            dV_3d.stride(0),
            dV_3d.stride(1),
            dV_3d.stride(2),
            N_QUERIES=n_q,
            N_KEYS=n_k,
            scale=scale,
            D=d,
            Q_TILE_SIZE=bwd_q_tile,
            K_TILE_SIZE=bwd_k_tile,
            is_causal=is_causal,
        )

        flash_bwd_dq_kernel[(triton.cdiv(n_q, bwd_q_tile), B)](
            Q_3d,
            K_3d,
            V_3d,
            dO_3d,
            L_2d,
            D_2d,
            dQ_3d,
            Q_3d.stride(0),
            Q_3d.stride(1),
            Q_3d.stride(2),
            K_3d.stride(0),
            K_3d.stride(1),
            K_3d.stride(2),
            V_3d.stride(0),
            V_3d.stride(1),
            V_3d.stride(2),
            dO_3d.stride(0),
            dO_3d.stride(1),
            dO_3d.stride(2),
            L_2d.stride(0),
            L_2d.stride(1),
            D_2d.stride(0),
            D_2d.stride(1),
            dQ_3d.stride(0),
            dQ_3d.stride(1),
            dQ_3d.stride(2),
            N_QUERIES=n_q,
            N_KEYS=n_k,
            scale=scale,
            D=d,
            Q_TILE_SIZE=bwd_q_tile,
            K_TILE_SIZE=bwd_k_tile,
            is_causal=is_causal,
        )

        return dQ_3d.reshape(q_shape), dK_3d.reshape(k_shape), dV_3d.reshape(k_shape), None
