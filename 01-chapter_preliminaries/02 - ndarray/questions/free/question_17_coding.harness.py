# HARNESS for: question_17_coding.md (same folder)
# QUESTION-SHA256: f9a605a8b663e769a7241b8975159640849fc0b4a65ea3e4fe9e6acebb892327
# VERIFIED: 2026-07-16 | torch 2.13.0, pandas 3.0.3, numpy 2.5.1, Python 3.13, CPU
# MANAGED-BY: validation/harness/check_sync.py (run it to detect drift)
# RUN: .venv/bin/python "<this file>"
"""
Harness for question_17_coding.md: Chunked Cosine Similarity
Verifies all testable claims from the answer key.
N_large reduced from 10000 to 2000 for speed (noted below).
"""

import torch
import math
import heapq
from typing import Generator, Tuple, Optional, List

# ── Part A: chunked_cosine_similarity ──────────────────────────────────────

def chunked_cosine_similarity(X: torch.Tensor,
                              chunk_size: int = 1000,
                              device: Optional[torch.device] = None) -> Generator[Tuple[torch.Tensor, torch.Tensor, torch.Tensor], None, None]:
    N, D = X.shape
    if device is not None:
        X = X.to(device)
    with torch.no_grad():
        norms = torch.norm(X, dim=1, keepdim=True)
        X_normalized = X / (norms + 1e-8)
    for i in range(0, N, chunk_size):
        end_i = min(i + chunk_size, N)
        X_chunk = X_normalized[i:end_i]
        for j in range(0, N, chunk_size):
            end_j = min(j + chunk_size, N)
            Y_chunk = X_normalized[j:end_j]
            with torch.no_grad():
                similarities = torch.matmul(X_chunk, Y_chunk.T)
            row_indices = torch.arange(i, end_i, device=X.device).unsqueeze(1).expand(-1, end_j - j)
            col_indices = torch.arange(j, end_j, device=X.device).unsqueeze(0).expand(end_i - i, -1)
            yield (row_indices, col_indices, similarities)
            del similarities, Y_chunk
            if torch.cuda.is_available() and X.device.type == 'cuda':
                torch.cuda.empty_cache()
        del X_chunk
        if torch.cuda.is_available() and X.device.type == 'cuda':
            torch.cuda.empty_cache()


# ── Part B: reconstruct_similarity_matrix ─────────────────────────────────

def reconstruct_similarity_matrix(X: torch.Tensor,
                                  chunk_size: int = 1000,
                                  device: Optional[torch.device] = None) -> torch.Tensor:
    N = X.shape[0]
    similarity_matrix = torch.zeros(N, N, device=device or X.device)
    for row_indices, col_indices, similarities in chunked_cosine_similarity(X, chunk_size, device):
        min_row, max_row = row_indices[0, 0].item(), row_indices[-1, 0].item() + 1
        min_col, max_col = col_indices[0, 0].item(), col_indices[0, -1].item() + 1
        similarity_matrix[min_row:max_row, min_col:max_col] = similarities
    return similarity_matrix


# ── Part C: find_top_k_similar_pairs ──────────────────────────────────────

def find_top_k_similar_pairs(X: torch.Tensor,
                             k: int,
                             chunk_size: int = 1000,
                             device: Optional[torch.device] = None,
                             exclude_diagonal: bool = True) -> List[Tuple[int, int, float]]:
    top_k_heap = []
    for row_indices, col_indices, similarities in chunked_cosine_similarity(X, chunk_size, device):
        flat_rows = row_indices.flatten()
        flat_cols = col_indices.flatten()
        flat_sims = similarities.flatten()
        for idx in range(len(flat_sims)):
            row_idx = flat_rows[idx].item()
            col_idx = flat_cols[idx].item()
            sim_val = flat_sims[idx].item()
            if exclude_diagonal and row_idx == col_idx:
                continue
            if len(top_k_heap) < k:
                heapq.heappush(top_k_heap, (sim_val, row_idx, col_idx))
            elif sim_val > top_k_heap[0][0]:
                heapq.heapreplace(top_k_heap, (sim_val, row_idx, col_idx))
    top_k_pairs = [(row, col, sim) for sim, row, col in sorted(top_k_heap, reverse=True)]
    return top_k_pairs


# ── CLAIM 1: Correctness – chunked matches reference ──────────────────────

print("=== CLAIM 1: Correctness test (small dataset, seed=42) ===")
torch.manual_seed(42)
X_small = torch.randn(10, 5)

def reference_cosine_similarity(X):
    X_norm = X / (torch.norm(X, dim=1, keepdim=True) + 1e-8)
    return torch.matmul(X_norm, X_norm.T)

reference_result = reference_cosine_similarity(X_small)
chunked_result = reconstruct_similarity_matrix(X_small, chunk_size=3)

max_diff = (reference_result - chunked_result).abs().max().item()
print(f"Max absolute difference between reference and chunked: {max_diff:.2e}")
claim1_passed = torch.allclose(reference_result, chunked_result, atol=1e-6)
print(f"CLAIM 1 (allclose atol=1e-6): {'PASS' if claim1_passed else 'FAIL'}")


# ── CLAIM 2: Memory estimates ──────────────────────────────────────────────

print("\n=== CLAIM 2: Memory estimate formulas ===")
N_large_orig = 10000
full_matrix_memory = N_large_orig * N_large_orig * 4 / (1024**2)
chunk_memory_estimate = 1000 * 1000 * 4 / (1024**2)
print(f"Full matrix memory (N=10000): {full_matrix_memory:.1f} MB  (claim: ~381.5 MB)")
print(f"Chunk memory estimate: {chunk_memory_estimate:.1f} MB  (claim: ~3.8 MB)")
# These are just printed/stated in the test; no assert, just verify formula
claim2_passed = abs(full_matrix_memory - 381.5) < 1.0 and abs(chunk_memory_estimate - 3.8) < 0.1
print(f"CLAIM 2 (memory formulas correct): {'PASS' if claim2_passed else 'FAIL'}")


# ── CLAIM 3: Total pairs count ─────────────────────────────────────────────
# NOTE: N_large reduced from 10000 to 2000 to finish in <60 seconds.
# The logic is identical; only the scale changes.

print("\n=== CLAIM 3: Total pairs count (N=2000, reduced from 10000 for speed) ===")
N_large = 2000
D = 50
torch.manual_seed(0)
X_large = torch.randn(N_large, D)

total_pairs = 0
max_chunk_size_seen = 0
for row_indices, col_indices, similarities in chunked_cosine_similarity(X_large, chunk_size=1000):
    chunk_size_actual = similarities.numel()
    max_chunk_size_seen = max(max_chunk_size_seen, chunk_size_actual)
    total_pairs += chunk_size_actual

expected_pairs = N_large * N_large
print(f"Total pairs processed: {total_pairs}")
print(f"Expected pairs: {expected_pairs}")
print(f"Max chunk size seen: {max_chunk_size_seen}")
claim3_passed = (total_pairs == expected_pairs)
print(f"CLAIM 3 (total_pairs == N*N): {'PASS' if claim3_passed else 'FAIL'}")


# ── CLAIM 4: Top-k finds expected pairs ───────────────────────────────────

print("\n=== CLAIM 4: Top-k similar pairs ===")
X_test = torch.tensor([
    [1.0, 0.0, 0.0],  # Vector 0
    [0.9, 0.1, 0.0],  # Vector 1 (similar to 0)
    [0.0, 1.0, 0.0],  # Vector 2
    [0.0, 0.9, 0.1],  # Vector 3 (similar to 2)
    [0.0, 0.0, 1.0],  # Vector 4
])

top_pairs = find_top_k_similar_pairs(X_test, k=3, exclude_diagonal=True)
print("Top 3 similar pairs:")
for i, (row, col, sim) in enumerate(top_pairs):
    print(f"  {i+1}. ({row}, {col}): {sim:.4f}")

expected_similar_pairs = [(0, 1), (1, 0), (2, 3), (3, 2)]
found_pairs = [(row, col) for row, col, _ in top_pairs]
claim4_passed = any(pair in found_pairs for pair in expected_similar_pairs[:2])
print(f"CLAIM 4 (top pairs include (0,1) or (1,0)): {'PASS' if claim4_passed else 'FAIL'}")


# ── CLAIM 5: CPU device compatibility ─────────────────────────────────────

print("\n=== CLAIM 5: CPU device compatibility ===")
torch.manual_seed(1)
X_cpu = torch.randn(100, 10)
cpu_result = reconstruct_similarity_matrix(X_cpu, chunk_size=50)
claim5_passed = (cpu_result.device.type == 'cpu')
print(f"Output device: {cpu_result.device.type}")
print(f"CLAIM 5 (output on CPU): {'PASS' if claim5_passed else 'FAIL'}")


# ── Summary ────────────────────────────────────────────────────────────────

print("\n=== SUMMARY ===")
claims = [
    ("CLAIM 1: chunked matches reference (atol=1e-6)", claim1_passed),
    ("CLAIM 2: memory formula values correct", claim2_passed),
    ("CLAIM 3: total_pairs == N*N", claim3_passed),
    ("CLAIM 4: top-k finds (0,1) or (1,0)", claim4_passed),
    ("CLAIM 5: CPU device compatibility", claim5_passed),
]
all_passed = True
for name, passed in claims:
    status = "PASS" if passed else "FAIL"
    print(f"  [{status}] {name}")
    if not passed:
        all_passed = False

print(f"\nAll claims: {'ALL PASSED' if all_passed else 'SOME FAILED'}")
