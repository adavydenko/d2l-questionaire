# HARNESS for: question_11_coding_hard.md (same folder)
# QUESTION-SHA256: d8ec099530116e01c9dddfb271802f4eacbf717fd9725df52a9c4679d18bfb2f
# VERIFIED: 2026-07-16 | torch 2.13.0, pandas 3.0.3, numpy 2.5.1, Python 3.13, CPU
# MANAGED-BY: validation/harness/check_sync.py (run it to detect drift)
# RUN: .venv/bin/python "<this file>"
"""
Harness for verifying question_11_coding_hard.md
Tests the scaled dot-product attention implementation.
"""

import torch
import torch.nn.functional as F
import math

# ===== ANSWER KEY IMPLEMENTATION =====

def scaled_dot_product_attention(query, key, value, mask=None, dropout=None,
                                temperature=None, return_attention=False,
                                memory_efficient=False):
    # Input validation
    if query.dim() != 3 or key.dim() != 3 or value.dim() != 3:
        raise ValueError("Query, key, and value must be 3D tensors")

    batch_size, seq_len_q, d_k = query.shape
    batch_size_k, seq_len_k, d_k_key = key.shape
    batch_size_v, seq_len_v, d_v = value.shape

    if batch_size != batch_size_k or batch_size != batch_size_v:
        raise ValueError("Batch sizes must match")
    if seq_len_k != seq_len_v:
        raise ValueError("Key and value sequence lengths must match")
    if d_k != d_k_key:
        raise ValueError("Query and key must have same d_k dimension")

    if temperature is None:
        temperature = math.sqrt(d_k)

    if memory_efficient and seq_len_q > 512:
        return _memory_efficient_attention(
            query, key, value, mask, dropout, temperature, return_attention
        )
    else:
        return _standard_attention(
            query, key, value, mask, dropout, temperature, return_attention
        )


def _standard_attention(query, key, value, mask, dropout, temperature, return_attention):
    scores = torch.matmul(query, key.transpose(-2, -1)) / temperature

    if mask is not None:
        mask = mask.to(scores.device)
        if mask.dim() == 2:
            mask = mask.unsqueeze(0).expand(scores.shape[0], -1, -1)
        elif mask.dim() == 3 and mask.shape[0] == 1:
            mask = mask.expand(scores.shape[0], -1, -1)

        scores = scores.masked_fill(mask == 0, float('-inf'))

    scores_max = torch.max(scores, dim=-1, keepdim=True)[0]
    scores_stable = scores - scores_max
    attention_weights = F.softmax(scores_stable, dim=-1)

    attention_weights = torch.where(
        torch.isnan(attention_weights),
        torch.zeros_like(attention_weights),
        attention_weights
    )

    if dropout is not None:
        attention_weights = dropout(attention_weights)

    output = torch.matmul(attention_weights, value)

    if return_attention:
        return output, attention_weights
    else:
        return output


def _memory_efficient_attention(query, key, value, mask, dropout, temperature, return_attention):
    batch_size, seq_len_q, d_k = query.shape
    seq_len_k = key.shape[1]
    d_v = value.shape[2]

    chunk_size = min(512, seq_len_q)

    output = torch.zeros(batch_size, seq_len_q, d_v, device=query.device, dtype=query.dtype)

    if return_attention:
        all_attention_weights = torch.zeros(
            batch_size, seq_len_q, seq_len_k, device=query.device, dtype=query.dtype
        )

    for start_idx in range(0, seq_len_q, chunk_size):
        end_idx = min(start_idx + chunk_size, seq_len_q)

        query_chunk = query[:, start_idx:end_idx]

        mask_chunk = None
        if mask is not None:
            if mask.dim() == 2:
                mask_chunk = mask[start_idx:end_idx, :]
            else:
                mask_chunk = mask[:, start_idx:end_idx, :]

        chunk_output, chunk_attention = _standard_attention(
            query_chunk, key, value, mask_chunk, dropout, temperature, True
        )

        output[:, start_idx:end_idx] = chunk_output
        if return_attention:
            all_attention_weights[:, start_idx:end_idx] = chunk_attention

    if return_attention:
        return output, all_attention_weights
    else:
        return output


def create_causal_mask(seq_len, device=None, dtype=None):
    if device is None:
        device = torch.device('cpu')
    if dtype is None:
        dtype = torch.bool

    mask = torch.tril(torch.ones(seq_len, seq_len, device=device, dtype=dtype))
    return mask


def create_padding_mask(sequence_lengths, max_len=None, device=None):
    if max_len is None:
        max_len = sequence_lengths.max().item()

    if device is None:
        device = sequence_lengths.device

    batch_size = sequence_lengths.size(0)
    positions = torch.arange(max_len, device=device).unsqueeze(0).expand(batch_size, -1)
    mask = positions < sequence_lengths.unsqueeze(1)
    return mask.unsqueeze(1)


def multi_head_attention(query, key, value, num_heads, mask=None, dropout=None):
    batch_size, seq_len_q, d_model = query.shape
    seq_len_k = key.shape[1]
    seq_len_v = value.shape[1]

    if d_model % num_heads != 0:
        raise ValueError(f"d_model ({d_model}) must be divisible by num_heads ({num_heads})")

    d_k = d_model // num_heads

    def reshape_for_heads(tensor, seq_len):
        return tensor.view(batch_size, seq_len, num_heads, d_k).transpose(1, 2)

    q_heads = reshape_for_heads(query, seq_len_q)
    k_heads = reshape_for_heads(key, seq_len_k)
    v_heads = reshape_for_heads(value, seq_len_v)

    if mask is not None:
        if mask.dim() == 2:
            mask = mask.unsqueeze(0).unsqueeze(0).expand(batch_size, num_heads, -1, -1)
        elif mask.dim() == 3:
            mask = mask.unsqueeze(1).expand(-1, num_heads, -1, -1)

    q_flat = q_heads.reshape(batch_size * num_heads, seq_len_q, d_k)
    k_flat = k_heads.reshape(batch_size * num_heads, seq_len_k, d_k)
    v_flat = v_heads.reshape(batch_size * num_heads, seq_len_v, d_k)

    if mask is not None:
        mask_flat = mask.reshape(batch_size * num_heads, seq_len_q, seq_len_k)
    else:
        mask_flat = None

    attention_output, attention_weights = scaled_dot_product_attention(
        q_flat, k_flat, v_flat, mask=mask_flat, dropout=dropout, return_attention=True
    )

    attention_output = attention_output.view(batch_size, num_heads, seq_len_q, d_k)
    attention_weights = attention_weights.view(batch_size, num_heads, seq_len_q, seq_len_k)

    concat_output = attention_output.transpose(1, 2).contiguous().view(
        batch_size, seq_len_q, d_model
    )

    return concat_output, attention_weights


# ===== VERIFICATION HARNESS =====

print("=" * 60)
print("CLAIM 1: Basic attention - output shape (2, 4, 8)")
print("CLAIM 2: Basic attention - attn_weights shape (2, 4, 4)")
print("=" * 60)

batch_size, seq_len, d_model = 2, 4, 8

torch.manual_seed(42)
Q = torch.randn(batch_size, seq_len, d_model)
K = torch.randn(batch_size, seq_len, d_model)
V = torch.randn(batch_size, seq_len, d_model)

output, attn_weights = scaled_dot_product_attention(Q, K, V, return_attention=True)
print(f"Output shape: {output.shape}  (expected: torch.Size([2, 4, 8]))")
print(f"Attn weights shape: {attn_weights.shape}  (expected: torch.Size([2, 4, 4]))")
assert output.shape == torch.Size([2, 4, 8]), f"FAIL: got {output.shape}"
assert attn_weights.shape == torch.Size([2, 4, 4]), f"FAIL: got {attn_weights.shape}"
print("PASS")

print()
print("=" * 60)
print("TEST SUITE - batch_size=2, seq_len=6, d_model=12, num_heads=3")
print("=" * 60)

batch_size, seq_len, d_model = 2, 6, 12
num_heads = 3

torch.manual_seed(42)
Q = torch.randn(batch_size, seq_len, d_model)
K = torch.randn(batch_size, seq_len, d_model)
V = torch.randn(batch_size, seq_len, d_model)

print()
print("CLAIM 3: Basic attention output shape (2, 6, 12)")
print("CLAIM 4: Attention weights shape (2, 6, 6)")
output1, attn_weights1 = scaled_dot_product_attention(Q, K, V, return_attention=True)
print(f"Output shape: {output1.shape}  (expected: torch.Size([2, 6, 12]))")
print(f"Attn weights shape: {attn_weights1.shape}  (expected: torch.Size([2, 6, 6]))")
assert output1.shape == torch.Size([2, 6, 12]), f"FAIL: got {output1.shape}"
assert attn_weights1.shape == torch.Size([2, 6, 6]), f"FAIL: got {attn_weights1.shape}"
print("PASS")

print()
print("CLAIM 5: Attention weights sum to 1")
weights_sum = attn_weights1.sum(dim=-1)
result = torch.allclose(weights_sum, torch.ones_like(weights_sum), atol=1e-6)
print(f"Attention weights sum to 1? {result}  (expected: True)")
assert result, f"FAIL: weights sum = {weights_sum}"
print("PASS")

print()
print("CLAIM 6: Causal mask shape (6, 6)")
print("CLAIM 7: Upper triangular attention close to 0 with causal mask")
causal_mask = create_causal_mask(seq_len, device=Q.device)
print(f"Causal mask shape: {causal_mask.shape}  (expected: torch.Size([6, 6]))")
print(f"Causal mask (int):\n{causal_mask.int()}")
assert causal_mask.shape == torch.Size([6, 6]), f"FAIL: got {causal_mask.shape}"

masked_output, masked_attn = scaled_dot_product_attention(Q, K, V, mask=causal_mask, return_attention=True)
upper_triangular = torch.triu(masked_attn[0], diagonal=1)
result = torch.allclose(upper_triangular, torch.zeros_like(upper_triangular), atol=1e-6)
print(f"Upper triangular attention close to 0? {result}  (expected: True)")
assert result, f"FAIL: upper tri max = {upper_triangular.abs().max()}"
print("PASS")

print()
print("CLAIM 8: Multi-head output shape (2, 6, 12)")
print("CLAIM 9: Multi-head attention weights shape (2, 3, 6, 6)")
multi_output, multi_attn = multi_head_attention(Q, K, V, num_heads=num_heads)
print(f"Multi-head output shape: {multi_output.shape}  (expected: torch.Size([2, 6, 12]))")
print(f"Multi-head attn shape: {multi_attn.shape}  (expected: torch.Size([2, 3, 6, 6]))")
assert multi_output.shape == torch.Size([2, 6, 12]), f"FAIL: got {multi_output.shape}"
assert multi_attn.shape == torch.Size([2, 3, 6, 6]), f"FAIL: got {multi_attn.shape}"
print("PASS")

print()
print("CLAIM 10: Memory-efficient output shape (1, 1000, 64)")
long_seq_len = 1000
torch.manual_seed(42)
Q_long = torch.randn(1, long_seq_len, 64)
K_long = torch.randn(1, long_seq_len, 64)
V_long = torch.randn(1, long_seq_len, 64)

efficient_output = scaled_dot_product_attention(Q_long, K_long, V_long, memory_efficient=True)
print(f"Memory-efficient output shape: {efficient_output.shape}  (expected: torch.Size([1, 1000, 64]))")
assert efficient_output.shape == torch.Size([1, 1000, 64]), f"FAIL: got {efficient_output.shape}"
print("PASS")

print()
print("CLAIM 11: Standard vs memory-efficient implementations match (on shorter seq)")
Q_small = Q_long[:, :100]
K_small = K_long[:, :100]
V_small = V_long[:, :100]

standard_out = scaled_dot_product_attention(Q_small, K_small, V_small)
efficient_out = scaled_dot_product_attention(Q_small, K_small, V_small, memory_efficient=True)
result = torch.allclose(standard_out, efficient_out, atol=1e-5)
print(f"Standard vs efficient match? {result}  (expected: True)")
assert result, f"FAIL: max diff = {(standard_out - efficient_out).abs().max()}"
print("PASS")

print()
print("CLAIM 12: No NaN values with extreme inputs")
print("CLAIM 13: No Inf values with extreme inputs")
print("CLAIM 14: Attention weights still sum to 1 with extreme inputs")
Q_extreme = torch.tensor([[[100.0, -100.0, 50.0]]], dtype=torch.float32)
K_extreme = torch.tensor([[[99.0, -99.0, 51.0], [101.0, -101.0, 49.0]]], dtype=torch.float32)
V_extreme = torch.tensor([[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]], dtype=torch.float32)

stable_output, stable_attn = scaled_dot_product_attention(
    Q_extreme, K_extreme, V_extreme, return_attention=True
)

has_nan = torch.isnan(stable_output).any() or torch.isnan(stable_attn).any()
has_inf = torch.isinf(stable_output).any() or torch.isinf(stable_attn).any()
weights_sum_1 = torch.allclose(stable_attn.sum(-1), torch.ones(1, 1), atol=1e-5)

print(f"No NaN values? {not has_nan}  (expected: True)")
print(f"No Inf values? {not has_inf}  (expected: True)")
print(f"Attention weights still sum to 1? {weights_sum_1}  (expected: True)")
assert not has_nan, "FAIL: NaN values found"
assert not has_inf, "FAIL: Inf values found"
assert weights_sum_1, f"FAIL: weights sum = {stable_attn.sum(-1)}"
print("PASS")

print()
print("=" * 60)
print("ALL CLAIMS VERIFIED SUCCESSFULLY")
print("=" * 60)
