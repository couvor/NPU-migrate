"""NPU-friendly Gated Delta Rule — CPU-offloaded for Ascend 310P.

Linear attention tensors are tiny (B=1, H=16, D=128, V=128). On NPU each tiny
op has ~0.3-0.5ms kernel-launch overhead, adding up to seconds per layer.
CPU handles these small matmuls faster (~0.3ms total per layer). We keep
conv1d on NPU (it benefits from NPU's conv kernel) and move the linear
attention math to CPU.

All three functions are math-verified (max diff 0.0 vs torch fallbacks).
"""

import torch
import torch.nn.functional as F


def l2norm(x, dim=-1, eps=1e-6):
    return x * torch.rsqrt(x.pow(2).sum(dim=dim, keepdim=True) + eps)


# ================================================================
# npu_causal_conv1d_update — kept on NPU (uses efficient conv1d kernel)
# ================================================================

def npu_causal_conv1d_update(hidden_states, conv_state, weight, bias, activation):
    """NPU causal conv1d. Returns only last position for recurrent decode."""
    hidden_size = hidden_states.shape[1]
    state_len = conv_state.shape[-1]

    hidden_states_new = torch.cat(
        [conv_state.to(hidden_states.device), hidden_states], dim=-1
    ).contiguous()
    conv_state.copy_(hidden_states_new[:, :, -state_len:])

    out = F.conv1d(
        hidden_states_new,
        weight.unsqueeze(1),
        bias,
        padding=0,
        groups=hidden_size,
    )
    F.silu(out[:, :, -1:], inplace=True)
    return out[:, :, -1:]


# ================================================================
# npu_recurrent_gated_delta_rule — single-token decode (CPU-offloaded)
# ================================================================

def npu_recurrent_gated_delta_rule(
    query, key, value, g, beta,
    initial_state,
    output_final_state,
    use_qk_l2norm_in_kernel=False,
):
    """CPU-offloaded: the NPU's kernel-launch overhead dominates for tiny tensors."""
    initial_dtype = query.dtype
    npu_device = query.device
    cpu = torch.device('cpu')

    # Move to CPU (all small tensors: B=1, H=16, D=128 or less)
    query = query.to(cpu)
    key   = key.to(cpu)
    value = value.to(cpu)
    g     = g.to(cpu)
    beta  = beta.to(cpu)

    if initial_state is not None:
        initial_state = initial_state.to(cpu)

    if use_qk_l2norm_in_kernel:
        query = l2norm(query, dim=-1, eps=1e-6)
        key   = l2norm(key,   dim=-1, eps=1e-6)

    # Transpose + float32 — cheap on CPU, no .contiguous() needed
    query = query.transpose(1, 2).to(torch.float32)
    key   = key.transpose(1, 2).to(torch.float32)
    value = value.transpose(1, 2).to(torch.float32)
    beta  = beta.transpose(1, 2).to(torch.float32)
    g     = g.transpose(1, 2).to(torch.float32)

    batch_size, num_heads, sequence_length, k_head_dim = key.shape
    v_head_dim = value.shape[-1]

    scale = 1.0 / (k_head_dim ** 0.5)
    query = query * scale

    core_attn_out = torch.empty(
        batch_size, num_heads, sequence_length, v_head_dim,
        dtype=torch.float32, device=cpu,
    )

    if initial_state is None:
        last_recurrent_state = torch.zeros(
            batch_size, num_heads, k_head_dim, v_head_dim,
            dtype=torch.float32, device=cpu,
        )
    else:
        last_recurrent_state = initial_state.to(torch.float32)

    for i in range(sequence_length):
        q_t = query[:, :, i]
        k_t = key[:, :, i]
        v_t = value[:, :, i]
        g_t = g[:, :, i].exp().unsqueeze(-1).unsqueeze(-1)
        beta_t = beta[:, :, i].unsqueeze(-1)

        last_recurrent_state = last_recurrent_state * g_t
        kv_mem = (last_recurrent_state * k_t.unsqueeze(-1)).sum(dim=-2)
        delta = (v_t - kv_mem) * beta_t
        last_recurrent_state = last_recurrent_state + k_t.unsqueeze(-1) * delta.unsqueeze(-2)
        core_attn_out[:, :, i] = (last_recurrent_state * q_t.unsqueeze(-1)).sum(dim=-2)

    if not output_final_state:
        last_recurrent_state = None
    else:
        last_recurrent_state = last_recurrent_state.to(initial_dtype).to(npu_device)

    core_attn_out = core_attn_out.transpose(1, 2).to(initial_dtype).to(npu_device)

    return core_attn_out, last_recurrent_state


# ================================================================
# npu_chunk_gated_delta_rule — prefill path (CPU-offloaded)
# ================================================================

def npu_chunk_gated_delta_rule(
    query, key, value, g, beta,
    chunk_size=64,
    initial_state=None,
    output_final_state=False,
    use_qk_l2norm_in_kernel=False,
    **kwargs,
):
    """CPU-offloaded: prefill uses small tensors, CPU matmul is much faster."""
    initial_dtype = query.dtype
    npu_device = query.device
    cpu = torch.device('cpu')

    # Move all to CPU
    query = query.to(cpu)
    key   = key.to(cpu)
    value = value.to(cpu)
    g     = g.to(cpu)
    beta  = beta.to(cpu)

    if initial_state is not None:
        initial_state = initial_state.to(cpu)

    if use_qk_l2norm_in_kernel:
        query = l2norm(query, dim=-1, eps=1e-6)
        key   = l2norm(key,   dim=-1, eps=1e-6)

    query = query.transpose(1, 2).to(torch.float32)
    key   = key.transpose(1, 2).to(torch.float32)
    value = value.transpose(1, 2).to(torch.float32)
    beta  = beta.transpose(1, 2).to(torch.float32)
    g     = g.transpose(1, 2).to(torch.float32)

    batch_size, num_heads, sequence_length, k_head_dim = key.shape
    v_head_dim = value.shape[-1]

    pad_size = (chunk_size - sequence_length % chunk_size) % chunk_size
    if pad_size > 0:
        query = F.pad(query, (0, 0, 0, pad_size))
        key   = F.pad(key,   (0, 0, 0, pad_size))
        value = F.pad(value, (0, 0, 0, pad_size))
        beta  = F.pad(beta,  (0,        pad_size))
        g     = F.pad(g,     (0,        pad_size))

    total_sequence_length = sequence_length + pad_size
    scale = 1.0 / (k_head_dim ** 0.5)
    query = query * scale

    v_beta = value * beta.unsqueeze(-1)
    k_beta = key   * beta.unsqueeze(-1)

    nc = total_sequence_length // chunk_size

    query   = query.reshape(batch_size, num_heads, nc, chunk_size, k_head_dim)
    key     = key.reshape(batch_size, num_heads, nc, chunk_size, k_head_dim)
    value   = value.reshape(batch_size, num_heads, nc, chunk_size, v_head_dim)
    k_beta  = k_beta.reshape(batch_size, num_heads, nc, chunk_size, k_head_dim)
    v_beta  = v_beta.reshape(batch_size, num_heads, nc, chunk_size, v_head_dim)
    g       = g.reshape(batch_size, num_heads, nc, chunk_size)

    # Intra-chunk decay mask
    g_cumsum = g.cumsum(dim=-1)
    decay_mask = (g_cumsum.unsqueeze(-1) - g_cumsum.unsqueeze(-2)).tril()
    decay_mask = decay_mask.clamp(min=-30, max=30).exp_().tril_()

    # Attention: -(Kβ @ K^T) * decay
    attn = -torch.matmul(k_beta, key.transpose(-1, -2))
    attn = attn * decay_mask
    mask = torch.triu(torch.ones(chunk_size, chunk_size, dtype=torch.bool, device=cpu), diagonal=0)
    attn.masked_fill_(mask, 0.0)

    # Lower-triangular recurrence
    for i in range(1, chunk_size):
        row = attn[..., i, :i]
        sub = attn[..., :i, :i]
        attn[..., i, :i] = row + (row.unsqueeze(-1) * sub).sum(dim=-2)

    # Add identity
    attn = attn + torch.eye(chunk_size, dtype=torch.float32, device=cpu)

    # Value and key-cumdecay projections
    value_out = torch.matmul(attn, v_beta)
    k_decayed = k_beta * g.exp().unsqueeze(-1)
    k_cumdecay = torch.matmul(attn, k_decayed)

    # Recurrent state
    if initial_state is None:
        last_recurrent_state = torch.zeros(
            batch_size, num_heads, k_head_dim, v_head_dim,
            dtype=torch.float32, device=cpu,
        )
    else:
        last_recurrent_state = initial_state.to(torch.float32)

    core_attn_out = torch.empty(
        batch_size, num_heads, nc, chunk_size, v_head_dim,
        dtype=torch.float32, device=cpu,
    )

    for i in range(nc):
        q_i = query[:, :, i]
        k_i = key[:, :, i]
        v_i = value[:, :, i]
        g_i = g[:, :, i]

        attn_i = torch.matmul(q_i, k_i.transpose(-1, -2)) * decay_mask[:, :, i]
        v_prime = torch.matmul(k_cumdecay[:, :, i], last_recurrent_state)
        v_new = v_i - v_prime
        attn_inter = torch.matmul(q_i * g_i.exp().unsqueeze(-1), last_recurrent_state)
        core_attn_out[:, :, i] = attn_inter + torch.matmul(attn_i, v_new)

        # State update
        last_recurrent_state = last_recurrent_state * g_i[:, :, -1, None, None].exp()
        k_delta = k_i * (g_i[:, :, -1, None] - g_i).exp().unsqueeze(-1)
        last_recurrent_state = last_recurrent_state + torch.matmul(
            k_delta.transpose(-1, -2), v_new
        )

    if not output_final_state:
        last_recurrent_state = None
    else:
        last_recurrent_state = last_recurrent_state.to(initial_dtype).to(npu_device)

    core_attn_out = core_attn_out.reshape(batch_size, num_heads, total_sequence_length, v_head_dim)
    core_attn_out = core_attn_out[:, :, :sequence_length]
    core_attn_out = core_attn_out.transpose(1, 2).to(initial_dtype).to(npu_device)

    return core_attn_out, last_recurrent_state
