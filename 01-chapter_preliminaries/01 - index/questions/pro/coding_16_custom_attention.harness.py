# HARNESS for: coding_16_custom_attention.md (same folder)
# QUESTION-SHA256: 9c054c3b749ca17add4cf2e5e25948073c3afa1ac2c304ee4d505c05abd1dd3f
# VERIFIED: 2026-07-16 | torch 2.13.0, pandas 3.0.3, numpy 2.5.1, Python 3.13, CPU
# MANAGED-BY: validation/harness/check_sync.py (run it to detect drift)
# RUN: .venv/bin/python "<this file>"
"""
Harness for verifying: coding_16_custom_attention.md
Tests all executable claims in the question and answer key.
"""

import matplotlib
matplotlib.use('Agg')

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import time
import numpy as np
import unittest

# Seed for reproducibility
torch.manual_seed(42)
np.random.seed(42)

# ─────────────────────────────────────────────────────────────
# Answer-key implementation (Part A)
# ─────────────────────────────────────────────────────────────

class WeightedAttention(nn.Module):
    def __init__(self, seq_len, d_model, init_method='xavier'):
        super(WeightedAttention, self).__init__()
        self.seq_len = seq_len
        self.d_model = d_model
        self.scale = 1.0 / math.sqrt(d_model)  # Scaling factor for stability

        # Initialize learnable position weights
        self.position_weights = nn.Parameter(
            torch.empty(seq_len, seq_len)
        )
        self._init_weights(init_method)

    def _init_weights(self, method='xavier'):
        """Initialize position weights with specified method"""
        if method == 'xavier':
            nn.init.xavier_uniform_(self.position_weights)
        elif method == 'zeros':
            nn.init.zeros_(self.position_weights)
        elif method == 'ones':
            nn.init.ones_(self.position_weights)
        else:
            nn.init.normal_(self.position_weights, mean=0.0, std=0.1)

    def forward(self, query, key, value, mask=None):
        # Input validation
        batch_size, seq_len, d_model = query.shape

        if key.shape != query.shape:
            raise ValueError(f"Key shape {key.shape} doesn't match query shape {query.shape}")
        if value.shape != query.shape:
            raise ValueError(f"Value shape {value.shape} doesn't match query shape {query.shape}")
        if seq_len != self.seq_len:
            raise ValueError(f"Sequence length {seq_len} doesn't match expected {self.seq_len}")
        if d_model != self.d_model:
            raise ValueError(f"Model dimension {d_model} doesn't match expected {self.d_model}")

        # 1. Compute attention scores: Q @ K^T / sqrt(d_model)
        scores = torch.matmul(query, key.transpose(-2, -1))  # (batch, seq_len, seq_len)
        scores = scores * self.scale  # Apply scaling

        # 2. Apply position weights (element-wise multiplication)
        weighted_scores = scores * self.position_weights.unsqueeze(0)  # (batch, seq_len, seq_len)

        # 3. Apply mask if provided
        if mask is not None:
            weighted_scores = weighted_scores.masked_fill(mask == 0, -1e9)

        # 4. Compute attention weights with numerical stability
        max_scores = torch.max(weighted_scores, dim=-1, keepdim=True)[0]
        stable_scores = weighted_scores - max_scores
        attention_weights = F.softmax(stable_scores, dim=-1)

        # 5. Apply attention to values
        output = torch.matmul(attention_weights, value)  # (batch, seq_len, d_model)

        return output, attention_weights

    def extra_repr(self):
        return f'seq_len={self.seq_len}, d_model={self.d_model}, scale={self.scale:.4f}'


# ─────────────────────────────────────────────────────────────
# Answer-key implementation (Part B)
# ─────────────────────────────────────────────────────────────

class AdvancedWeightedAttention(WeightedAttention):
    def __init__(self, seq_len, d_model, init_method='xavier', dropout=0.1):
        super().__init__(seq_len, d_model, init_method)
        self.dropout = nn.Dropout(dropout)

    def forward_memory_efficient(self, query, key, value, mask=None, chunk_size=64):
        """Memory-efficient forward pass for long sequences"""
        batch_size, seq_len, d_model = query.shape

        if seq_len <= chunk_size:
            return self.forward(query, key, value, mask)

        outputs = []
        attention_weights_list = []

        for i in range(0, seq_len, chunk_size):
            end_i = min(i + chunk_size, seq_len)

            q_chunk = query[:, i:end_i, :]
            k_chunk = key
            v_chunk = value

            scores = torch.matmul(q_chunk, k_chunk.transpose(-2, -1)) * self.scale

            pos_weights_chunk = self.position_weights[i:end_i, :]
            weighted_scores = scores * pos_weights_chunk.unsqueeze(0)

            if mask is not None:
                mask_chunk = mask[:, i:end_i, :]
                weighted_scores = weighted_scores.masked_fill(mask_chunk == 0, -1e9)

            max_scores = torch.max(weighted_scores, dim=-1, keepdim=True)[0]
            stable_scores = weighted_scores - max_scores
            attention_weights = F.softmax(stable_scores, dim=-1)
            attention_weights = self.dropout(attention_weights)

            chunk_output = torch.matmul(attention_weights, v_chunk)

            outputs.append(chunk_output)
            attention_weights_list.append(attention_weights)

        final_output = torch.cat(outputs, dim=1)
        final_attention = torch.cat(attention_weights_list, dim=1)

        return final_output, final_attention

    def get_attention_weights(self, query, key, value, mask=None):
        """Extract attention weights for visualization"""
        with torch.no_grad():
            _, attention_weights = self.forward(query, key, value, mask)
            return attention_weights.cpu().numpy()

    def create_causal_mask(self, seq_len, device=None):
        """Create causal (lower triangular) mask"""
        mask = torch.tril(torch.ones(seq_len, seq_len, device=device))
        return mask.unsqueeze(0)  # Add batch dimension

    def create_padding_mask(self, seq_lengths, max_len=None, device=None):
        """Create padding mask from sequence lengths"""
        batch_size = len(seq_lengths)
        max_len = max_len or max(seq_lengths)

        mask = torch.zeros(batch_size, max_len, max_len, device=device)

        for i, length in enumerate(seq_lengths):
            mask[i, :length, :length] = 1

        return mask

    def analyze_gradients(self, query, key, value, target_output):
        """Analyze gradient flow through attention mechanism"""
        query.requires_grad_(True)
        key.requires_grad_(True)
        value.requires_grad_(True)

        output, attention_weights = self.forward(query, key, value)

        loss = F.mse_loss(output, target_output)
        loss.backward()

        gradient_info = {
            'query_grad_norm': torch.norm(query.grad).item(),
            'key_grad_norm': torch.norm(key.grad).item(),
            'value_grad_norm': torch.norm(value.grad).item(),
            'position_weights_grad_norm': torch.norm(self.position_weights.grad).item(),
            'max_attention_weight': torch.max(attention_weights).item(),
            'min_attention_weight': torch.min(attention_weights).item(),
            'attention_entropy': self._compute_attention_entropy(attention_weights)
        }

        return gradient_info

    def _compute_attention_entropy(self, attention_weights):
        """Compute entropy of attention distribution"""
        eps = 1e-8
        entropy = -torch.sum(attention_weights * torch.log(attention_weights + eps), dim=-1)
        return torch.mean(entropy).item()


# ─────────────────────────────────────────────────────────────
# Test suite (Part C)
# ─────────────────────────────────────────────────────────────

class TestWeightedAttention(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.batch_size = 4
        self.seq_len = 8
        self.d_model = 16
        self.attention = WeightedAttention(self.seq_len, self.d_model)

        self.query = torch.randn(self.batch_size, self.seq_len, self.d_model)
        self.key = torch.randn(self.batch_size, self.seq_len, self.d_model)
        self.value = torch.randn(self.batch_size, self.seq_len, self.d_model)

    def test_output_shape(self):
        """Test 1: Correctness - Verify output shapes"""
        output, attention_weights = self.attention(self.query, self.key, self.value)

        expected_output_shape = (self.batch_size, self.seq_len, self.d_model)
        expected_attention_shape = (self.batch_size, self.seq_len, self.seq_len)

        print(f"\nCLAIM: output shape == {expected_output_shape}")
        print(f"ACTUAL: output.shape = {tuple(output.shape)}")
        print(f"CLAIM: attention_weights shape == {expected_attention_shape}")
        print(f"ACTUAL: attention_weights.shape = {tuple(attention_weights.shape)}")

        self.assertEqual(output.shape, expected_output_shape)
        self.assertEqual(attention_weights.shape, expected_attention_shape)
        print("PASS: output shapes correct")

    def test_attention_weights_sum_to_one(self):
        """Test attention weights sum to 1 along last dimension"""
        _, attention_weights = self.attention(self.query, self.key, self.value)

        attention_sums = torch.sum(attention_weights, dim=-1)
        expected = torch.ones_like(attention_sums)

        max_diff = torch.max(torch.abs(attention_sums - expected)).item()
        print(f"\nCLAIM: attention weights sum to 1 (atol=1e-6)")
        print(f"ACTUAL: max deviation from 1.0 = {max_diff:.2e}")

        self.assertTrue(torch.allclose(attention_sums, expected, atol=1e-6))
        print("PASS: attention weights sum to 1")

    def test_gradient_flow(self):
        """Test 2: Gradient Test - Ensure gradients flow correctly"""
        query = self.query.clone().requires_grad_(True)
        key = self.key.clone().requires_grad_(True)
        value = self.value.clone().requires_grad_(True)

        output, _ = self.attention(query, key, value)

        target = torch.randn_like(output)
        loss = F.mse_loss(output, target)
        loss.backward()

        print(f"\nCLAIM: gradients exist and are non-zero for query, key, value, position_weights")
        print(f"ACTUAL: query.grad is None = {query.grad is None}")
        print(f"ACTUAL: key.grad is None = {key.grad is None}")
        print(f"ACTUAL: value.grad is None = {value.grad is None}")
        print(f"ACTUAL: position_weights.grad is None = {self.attention.position_weights.grad is None}")
        print(f"ACTUAL: |query.grad|.sum = {torch.sum(torch.abs(query.grad)).item():.6f}")
        print(f"ACTUAL: |key.grad|.sum = {torch.sum(torch.abs(key.grad)).item():.6f}")
        print(f"ACTUAL: |value.grad|.sum = {torch.sum(torch.abs(value.grad)).item():.6f}")
        print(f"ACTUAL: |position_weights.grad|.sum = {torch.sum(torch.abs(self.attention.position_weights.grad)).item():.6f}")

        self.assertIsNotNone(query.grad)
        self.assertIsNotNone(key.grad)
        self.assertIsNotNone(value.grad)
        self.assertIsNotNone(self.attention.position_weights.grad)

        self.assertTrue(torch.sum(torch.abs(query.grad)) > 1e-8)
        self.assertTrue(torch.sum(torch.abs(key.grad)) > 1e-8)
        self.assertTrue(torch.sum(torch.abs(value.grad)) > 1e-8)
        self.assertTrue(torch.sum(torch.abs(self.attention.position_weights.grad)) > 1e-8)
        print("PASS: gradients exist and are non-zero")

    def test_numerical_stability_extreme_values(self):
        """Test 3: Numerical Stability - Test with extreme input values"""
        large_query = torch.ones_like(self.query) * 100
        large_key = torch.ones_like(self.key) * 100
        large_value = torch.ones_like(self.value) * 100

        print(f"\nCLAIM: no NaN/Inf with large values (100)")
        try:
            output, attention_weights = self.attention(large_query, large_key, large_value)
            has_nan_out = torch.isnan(output).any().item()
            has_inf_out = torch.isinf(output).any().item()
            has_nan_attn = torch.isnan(attention_weights).any().item()
            has_inf_attn = torch.isinf(attention_weights).any().item()
            print(f"ACTUAL: output has NaN={has_nan_out}, Inf={has_inf_out}")
            print(f"ACTUAL: attention has NaN={has_nan_attn}, Inf={has_inf_attn}")
            self.assertFalse(has_nan_out)
            self.assertFalse(has_inf_out)
            self.assertFalse(has_nan_attn)
            self.assertFalse(has_inf_attn)
            print("PASS: no NaN/Inf with large values")
        except Exception as e:
            self.fail(f"Numerical stability test failed with extreme values: {e}")

        small_query = torch.ones_like(self.query) * 1e-6
        small_key = torch.ones_like(self.key) * 1e-6
        small_value = torch.ones_like(self.value) * 1e-6

        print(f"\nCLAIM: no NaN/Inf with small values (1e-6)")
        try:
            output, attention_weights = self.attention(small_query, small_key, small_value)
            has_nan_out = torch.isnan(output).any().item()
            has_inf_out = torch.isinf(output).any().item()
            print(f"ACTUAL: output has NaN={has_nan_out}, Inf={has_inf_out}")
            self.assertFalse(has_nan_out)
            self.assertFalse(has_inf_out)
            print("PASS: no NaN/Inf with small values")
        except Exception as e:
            self.fail(f"Numerical stability test failed with small values: {e}")

    def test_performance_comparison(self):
        """Test 4: Performance Comparison with baseline"""
        def baseline_attention(q, k, v):
            scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d_model)
            attention = F.softmax(scores, dim=-1)
            return torch.matmul(attention, v)

        # Warm up
        for _ in range(10):
            _ = self.attention(self.query, self.key, self.value)
            _ = baseline_attention(self.query, self.key, self.value)

        # Time custom implementation
        start_time = time.time()
        for _ in range(100):
            output_custom, _ = self.attention(self.query, self.key, self.value)
        custom_time = time.time() - start_time

        # Time baseline
        start_time = time.time()
        for _ in range(100):
            output_baseline = baseline_attention(self.query, self.key, self.value)
        baseline_time = time.time() - start_time

        slowdown = custom_time / baseline_time
        print(f"\nCustom attention time: {custom_time:.4f}s")
        print(f"Baseline attention time: {baseline_time:.4f}s")
        print(f"Slowdown factor: {slowdown:.2f}x")
        print(f"CLAIM: slowdown < 5.0x")
        print(f"ACTUAL: slowdown = {slowdown:.2f}x")

        self.assertLess(slowdown, 5.0)
        print("PASS: performance within 5x of baseline")

    def test_edge_cases(self):
        """Test 5: Edge Case Handling"""
        print(f"\nCLAIM: batch_size=1 output shape == (1, {self.seq_len}, {self.d_model})")
        single_query = self.query[:1]
        single_key = self.key[:1]
        single_value = self.value[:1]

        output, attention = self.attention(single_query, single_key, single_value)
        print(f"ACTUAL: output.shape = {tuple(output.shape)}")
        self.assertEqual(output.shape, (1, self.seq_len, self.d_model))
        print("PASS: batch_size=1 works correctly")

        print(f"\nCLAIM: shape mismatch raises ValueError")
        wrong_shape_key = torch.randn(self.batch_size, self.seq_len + 1, self.d_model)

        try:
            self.attention(self.query, wrong_shape_key, self.value)
            print("FAIL: ValueError NOT raised!")
            self.fail("Should have raised ValueError")
        except ValueError as e:
            print(f"ACTUAL: ValueError raised: {e}")
            print("PASS: ValueError raised for shape mismatch")

        print(f"\nCLAIM: masked positions have near-zero attention (< 1e-5)")
        mask = torch.tril(torch.ones(self.batch_size, self.seq_len, self.seq_len))
        output, attention = self.attention(self.query, self.key, self.value, mask=mask)

        masked_positions = (mask == 0)
        masked_attention_values = attention[masked_positions]
        max_masked_attn = torch.max(masked_attention_values).item() if masked_attention_values.numel() > 0 else 0.0
        print(f"ACTUAL: max masked attention value = {max_masked_attn:.2e}")
        self.assertTrue(torch.all(masked_attention_values < 1e-5))
        print("PASS: masked positions have near-zero attention")

    def test_initialization_methods(self):
        """Test different weight initialization methods"""
        init_methods = ['xavier', 'zeros', 'ones', 'normal']

        print(f"\nCLAIM: all init methods work and forward pass produces correct shape")
        for method in init_methods:
            attention = WeightedAttention(self.seq_len, self.d_model, init_method=method)

            self.assertFalse(torch.allclose(
                attention.position_weights,
                torch.zeros_like(attention.position_weights)
            ) and method != 'zeros')

            output, _ = attention(self.query, self.key, self.value)
            expected_shape = (self.batch_size, self.seq_len, self.d_model)
            print(f"  method={method}: output.shape = {tuple(output.shape)}")
            self.assertEqual(output.shape, expected_shape)
        print("PASS: all initialization methods work")


# ─────────────────────────────────────────────────────────────
# Example usage demonstration (from answer key)
# ─────────────────────────────────────────────────────────────

def run_example_usage():
    print("\n=== Example Usage ===")

    torch.manual_seed(42)
    attention = AdvancedWeightedAttention(seq_len=10, d_model=64)

    batch_size = 2
    query = torch.randn(batch_size, 10, 64)
    key = torch.randn(batch_size, 10, 64)
    value = torch.randn(batch_size, 10, 64)

    # Forward pass
    output, attention_weights = attention(query, key, value)
    print(f"Output shape: {output.shape}")
    print(f"Attention weights shape: {attention_weights.shape}")
    print(f"CLAIM: Output shape = torch.Size([2, 10, 64])")
    print(f"CLAIM: Attention weights shape = torch.Size([2, 10, 10])")
    assert output.shape == torch.Size([2, 10, 64]), f"Expected (2,10,64) but got {output.shape}"
    assert attention_weights.shape == torch.Size([2, 10, 10]), f"Expected (2,10,10) but got {attention_weights.shape}"

    # Memory-efficient forward (chunk_size=5 < seq_len=10, so chunking path used)
    output_efficient, _ = attention.forward_memory_efficient(query, key, value, chunk_size=5)
    print(f"Memory-efficient output shape: {output_efficient.shape}")
    print(f"CLAIM: Memory-efficient output shape = torch.Size([2, 10, 64])")
    assert output_efficient.shape == torch.Size([2, 10, 64]), f"Expected (2,10,64) but got {output_efficient.shape}"

    # Causal mask
    causal_mask = attention.create_causal_mask(10, device=query.device)
    masked_output, masked_attention = attention(query, key, value, mask=causal_mask)
    print(f"Masked output shape: {masked_output.shape}")
    print(f"CLAIM: Masked output shape = torch.Size([2, 10, 64])")
    assert masked_output.shape == torch.Size([2, 10, 64]), f"Expected (2,10,64) but got {masked_output.shape}"

    # Gradient analysis
    target = torch.randn_like(output)
    # Need fresh tensors for grad analysis (the previous forward pass consumed grads)
    query2 = torch.randn(batch_size, 10, 64)
    key2 = torch.randn(batch_size, 10, 64)
    value2 = torch.randn(batch_size, 10, 64)
    # Reset position_weights grad so analyze_gradients can work cleanly
    if attention.position_weights.grad is not None:
        attention.position_weights.grad.zero_()
    grad_info = attention.analyze_gradients(query2, key2, value2, torch.randn(batch_size, 10, 64))
    print(f"Gradient analysis: {grad_info}")
    print("PASS: all example usage shapes correct and gradient analysis runs")


if __name__ == "__main__":
    print("=" * 60)
    print("Running TestWeightedAttention suite")
    print("=" * 60)

    suite = unittest.TestLoader().loadTestsFromTestCase(TestWeightedAttention)
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)

    run_example_usage()

    if result.wasSuccessful():
        print("\n=== ALL TESTS PASSED ===")
    else:
        print(f"\n=== FAILURES: {len(result.failures)}, ERRORS: {len(result.errors)} ===")
        for test, traceback in result.failures + result.errors:
            print(f"\nFAILED: {test}")
            print(traceback)
