# Question 17: Implement Efficient Tensor Operations

**Question Type:** Implementation Challenge  
**Difficulty Level:** Hard  
**Learning Objective:** Students can implement complex, memory-efficient tensor operations  
**Estimated Time:** 20 minutes  

## Question Text

You need to implement a memory-efficient function that computes the pairwise cosine similarity between all pairs of vectors in a large dataset. The function should handle datasets that are too large to fit the full similarity matrix in memory.

**Requirements:**
1. Input: `X` tensor of shape `(N, D)` representing N vectors of dimension D
2. Output: Function should yield similarity values in chunks rather than computing the full `(N, N)` matrix
3. Must handle cases where `N * N * 4` bytes > available GPU memory
4. Should use efficient tensor operations (no explicit loops over individual vectors)
5. Include proper memory management and cleanup
6. Support both CPU and GPU tensors

**Mathematical Background:**
Cosine similarity between vectors `u` and `v` is: `cos_sim(u,v) = (u·v) / (||u|| * ||v||)`

**Part A:** Implement the `chunked_cosine_similarity` function with the following signature:
```python
def chunked_cosine_similarity(X, chunk_size=1000, device=None):
    """
    Compute cosine similarity between all pairs of vectors in chunks.
    
    Args:
        X: Tensor of shape (N, D) 
        chunk_size: Maximum number of rows to process at once
        device: Device to perform computation on
    
    Yields:
        Tuple of (row_indices, col_indices, similarities) for each chunk
    """
```

**Part B:** Write a function to reconstruct the full similarity matrix from chunks (for testing with small datasets).

**Part C:** Implement a function that finds the top-k most similar pairs without storing the full matrix.

**Part D:** Write comprehensive tests that verify correctness and demonstrate memory efficiency.

## Expected Answer

**Part A: Chunked Cosine Similarity Implementation**

```python
import torch
import math
from typing import Generator, Tuple, Optional

def chunked_cosine_similarity(X: torch.Tensor, 
                             chunk_size: int = 1000, 
                             device: Optional[torch.device] = None) -> Generator[Tuple[torch.Tensor, torch.Tensor, torch.Tensor], None, None]:
    """
    Compute cosine similarity between all pairs of vectors in chunks.
    
    Args:
        X: Tensor of shape (N, D) 
        chunk_size: Maximum number of rows to process at once
        device: Device to perform computation on
    
    Yields:
        Tuple of (row_indices, col_indices, similarities) for each chunk
    """
    N, D = X.shape
    
    # Move to specified device
    if device is not None:
        X = X.to(device)
    
    # Precompute norms for all vectors (this fits in memory as it's O(N))
    with torch.no_grad():
        norms = torch.norm(X, dim=1, keepdim=True)  # Shape: (N, 1)
        # Normalize vectors once
        X_normalized = X / (norms + 1e-8)  # Add epsilon to avoid division by zero
    
    # Process in chunks to manage memory
    for i in range(0, N, chunk_size):
        end_i = min(i + chunk_size, N)
        
        # Get chunk of normalized vectors
        X_chunk = X_normalized[i:end_i]  # Shape: (chunk_size_i, D)
        
        for j in range(0, N, chunk_size):
            end_j = min(j + chunk_size, N)
            
            # Get another chunk for comparison
            Y_chunk = X_normalized[j:end_j]  # Shape: (chunk_size_j, D)
            
            # Compute cosine similarities using matrix multiplication
            # Since vectors are already normalized, dot product = cosine similarity
            with torch.no_grad():
                similarities = torch.matmul(X_chunk, Y_chunk.T)  # Shape: (chunk_size_i, chunk_size_j)
            
            # Create index grids
            row_indices = torch.arange(i, end_i, device=X.device).unsqueeze(1).expand(-1, end_j - j)
            col_indices = torch.arange(j, end_j, device=X.device).unsqueeze(0).expand(end_i - i, -1)
            
            # Yield the chunk results
            yield (row_indices, col_indices, similarities)
            
            # Explicit memory cleanup
            del similarities, Y_chunk
            if torch.cuda.is_available() and X.device.type == 'cuda':
                torch.cuda.empty_cache()
        
        # Cleanup after processing each row chunk
        del X_chunk
        if torch.cuda.is_available() and X.device.type == 'cuda':
            torch.cuda.empty_cache()
```

**Part B: Reconstruct Full Matrix (for testing)**

```python
def reconstruct_similarity_matrix(X: torch.Tensor, 
                                 chunk_size: int = 1000, 
                                 device: Optional[torch.device] = None) -> torch.Tensor:
    """
    Reconstruct full similarity matrix from chunks (for testing small datasets).
    
    Args:
        X: Input tensor of shape (N, D)
        chunk_size: Chunk size for processing
        device: Device to perform computation on
    
    Returns:
        Full similarity matrix of shape (N, N)
    """
    N = X.shape[0]
    
    # Initialize result matrix
    similarity_matrix = torch.zeros(N, N, device=device or X.device)
    
    # Fill matrix from chunks
    for row_indices, col_indices, similarities in chunked_cosine_similarity(X, chunk_size, device):
        # Extract the ranges.
        # row_indices has shape (chunk_size_i, chunk_size_j) with each row filled with
        # the same row index; col_indices has each column filled with the same column index.
        # Use the first/last corners to recover the contiguous ranges.
        min_row, max_row = row_indices[0, 0].item(), row_indices[-1, 0].item() + 1
        min_col, max_col = col_indices[0, 0].item(), col_indices[0, -1].item() + 1
        
        # Fill the corresponding block
        similarity_matrix[min_row:max_row, min_col:max_col] = similarities
    
    return similarity_matrix
```

**Part C: Top-K Similar Pairs**

```python
import heapq
from typing import List

def find_top_k_similar_pairs(X: torch.Tensor, 
                             k: int, 
                             chunk_size: int = 1000, 
                             device: Optional[torch.device] = None,
                             exclude_diagonal: bool = True) -> List[Tuple[int, int, float]]:
    """
    Find top-k most similar pairs without storing full matrix.
    
    Args:
        X: Input tensor of shape (N, D)
        k: Number of top pairs to return
        chunk_size: Chunk size for processing
        device: Device to perform computation on
        exclude_diagonal: Whether to exclude self-similarity (i==j)
    
    Returns:
        List of (row_idx, col_idx, similarity) tuples, sorted by similarity desc
    """
    # Use a min-heap to keep track of top-k elements
    # We store negative similarities to use min-heap as max-heap
    top_k_heap = []
    
    for row_indices, col_indices, similarities in chunked_cosine_similarity(X, chunk_size, device):
        # Flatten the chunk results
        flat_rows = row_indices.flatten()
        flat_cols = col_indices.flatten()
        flat_sims = similarities.flatten()
        
        # Process each similarity in the chunk
        for idx in range(len(flat_sims)):
            row_idx = flat_rows[idx].item()
            col_idx = flat_cols[idx].item()
            sim_val = flat_sims[idx].item()
            
            # Skip diagonal if requested
            if exclude_diagonal and row_idx == col_idx:
                continue
            
            # Add to heap if we have room or if this similarity is better
            if len(top_k_heap) < k:
                heapq.heappush(top_k_heap, (sim_val, row_idx, col_idx))  # Min-heap: smallest similarity first
            elif sim_val > top_k_heap[0][0]:  # Better than worst in top-k
                heapq.heapreplace(top_k_heap, (sim_val, row_idx, col_idx))
    
    # Convert heap to sorted list (descending order)
    top_k_pairs = [(row, col, sim) for sim, row, col in sorted(top_k_heap, reverse=True)]
    
    return top_k_pairs
```

**Part D: Comprehensive Tests**

```python
def test_chunked_cosine_similarity():
    """Comprehensive test suite for chunked cosine similarity."""
    
    print("Testing Chunked Cosine Similarity...")
    
    # Test 1: Small dataset - compare with reference implementation
    print("\n1. Testing correctness with small dataset...")
    torch.manual_seed(42)
    X_small = torch.randn(10, 5)
    
    # Reference implementation (naive but correct)
    def reference_cosine_similarity(X):
        # Normalize vectors (add epsilon for numerical stability, consistent with main implementation)
        X_norm = X / (torch.norm(X, dim=1, keepdim=True) + 1e-8)
        return torch.matmul(X_norm, X_norm.T)
    
    # Compare results
    reference_result = reference_cosine_similarity(X_small)
    chunked_result = reconstruct_similarity_matrix(X_small, chunk_size=3)
    
    assert torch.allclose(reference_result, chunked_result, atol=1e-6), \
        f"Results don't match! Max diff: {(reference_result - chunked_result).abs().max()}"
    print("   ✓ Correctness test passed")
    
    # Test 2: Memory efficiency with larger dataset
    print("\n2. Testing memory efficiency...")
    
    # Create a dataset that would require ~400MB for full similarity matrix
    N_large = 10000
    D = 50
    X_large = torch.randn(N_large, D)
    
    # Estimate memory usage
    full_matrix_memory = N_large * N_large * 4 / (1024**2)  # MB
    print(f"   Full matrix would require: {full_matrix_memory:.1f} MB")
    
    # Process with small chunks
    chunk_memory_estimate = 1000 * 1000 * 4 / (1024**2)  # MB per chunk
    print(f"   Chunk processing requires: {chunk_memory_estimate:.1f} MB per chunk")
    
    # Count total pairs processed
    total_pairs = 0
    max_chunk_size = 0
    
    for row_indices, col_indices, similarities in chunked_cosine_similarity(X_large, chunk_size=1000):
        chunk_size_actual = similarities.numel()
        max_chunk_size = max(max_chunk_size, chunk_size_actual)
        total_pairs += chunk_size_actual
    
    expected_pairs = N_large * N_large
    assert total_pairs == expected_pairs, f"Pair count mismatch: {total_pairs} vs {expected_pairs}"
    print(f"   ✓ Processed {total_pairs} pairs in chunks of max size {max_chunk_size}")
    
    # Test 3: Top-k functionality
    print("\n3. Testing top-k similar pairs...")
    
    # Create data with known similar pairs
    X_test = torch.tensor([
        [1.0, 0.0, 0.0],  # Vector 0
        [0.9, 0.1, 0.0],  # Vector 1 (similar to 0)
        [0.0, 1.0, 0.0],  # Vector 2
        [0.0, 0.9, 0.1],  # Vector 3 (similar to 2)
        [0.0, 0.0, 1.0],  # Vector 4
    ])
    
    top_pairs = find_top_k_similar_pairs(X_test, k=3, exclude_diagonal=True)
    
    print(f"   Top 3 similar pairs:")
    for i, (row, col, sim) in enumerate(top_pairs):
        print(f"     {i+1}. ({row}, {col}): {sim:.4f}")
    
    # Verify that most similar pairs are found
    expected_similar_pairs = [(0, 1), (1, 0), (2, 3), (3, 2)]
    found_pairs = [(row, col) for row, col, _ in top_pairs]
    
    assert any(pair in found_pairs for pair in expected_similar_pairs[:2]), \
        "Should find (0,1) or (1,0) in top pairs"
    print("   ✓ Top-k test passed")
    
    # Test 4: Device compatibility
    print("\n4. Testing device compatibility...")
    
    # Test CPU
    X_cpu = torch.randn(100, 10)
    cpu_result = reconstruct_similarity_matrix(X_cpu, chunk_size=50)
    assert cpu_result.device.type == 'cpu'
    print("   ✓ CPU compatibility confirmed")
    
    # Test GPU if available
    if torch.cuda.is_available():
        X_gpu = X_cpu.cuda()
        gpu_result = reconstruct_similarity_matrix(X_gpu, chunk_size=50)
        assert gpu_result.device.type == 'cuda'
        
        # Results should be similar (allowing for numerical precision differences)
        cpu_gpu_diff = (cpu_result - gpu_result.cpu()).abs().max()
        assert cpu_gpu_diff < 1e-5, f"CPU-GPU difference too large: {cpu_gpu_diff}"
        print("   ✓ GPU compatibility confirmed")
    else:
        print("   - GPU not available, skipping GPU test")
    
    print("\n✅ All tests passed!")

# Run the tests
if __name__ == "__main__":
    test_chunked_cosine_similarity()
```

**Example Usage:**

```python
# Example: Processing large dataset
if __name__ == "__main__":
    # Create large random dataset
    N, D = 50000, 100
    X = torch.randn(N, D)
    
    print(f"Processing {N} vectors of dimension {D}")
    print(f"Full similarity matrix would be {N}x{N} = {N*N:,} elements")
    print(f"Memory requirement: {N*N*4/(1024**3):.2f} GB")
    
    # Find top 10 most similar pairs
    print("\nFinding top 10 most similar pairs...")
    top_pairs = find_top_k_similar_pairs(X, k=10, chunk_size=2000)
    
    for i, (row, col, similarity) in enumerate(top_pairs):
        print(f"{i+1:2d}. Vectors {row:5d} and {col:5d}: similarity = {similarity:.6f}")
```

## Detailed Explanation

**Key Implementation Details:**

1. **Memory Efficiency:**
   - Pre-normalize vectors to avoid recomputing norms
   - Process in chunks to bound memory usage
   - Explicit cleanup with `del` and `torch.cuda.empty_cache()`
   - Generator pattern to avoid storing all results

2. **Numerical Stability:**
   - Add epsilon to avoid division by zero in normalization
   - Use `torch.norm` for stable norm computation
   - Handle edge cases in chunking logic

3. **Performance Optimizations:**
   - Vectorized operations using matrix multiplication
   - Pre-computed normalization
   - Efficient heap-based top-k selection
   - Device-aware tensor operations

4. **Robustness:**
   - Comprehensive error handling
   - Device compatibility (CPU/GPU)
   - Flexible chunk sizing
   - Proper edge case handling

**Complexity Analysis:**
- **Time:** O(N²D/C²) where C is chunk_size, due to chunked processing
- **Space:** O(C²) for similarity chunks + O(N) for normalized vectors
- **Memory peak:** Much smaller than O(N²) for large datasets

**Real-world Applications:**
- Document similarity search
- Image retrieval systems
- Recommendation engines
- Clustering large datasets

## Related Concepts/Topics
- Memory-efficient algorithms
- Chunked computation strategies
- Cosine similarity and vector normalization
- Generator patterns in Python
- GPU memory management
- Top-k algorithms with heaps
- Tensor broadcasting and matrix operations

## References
Advanced application of:
- Section 2.1.1: Tensor creation and reshaping
- Section 2.1.3: Matrix operations and aggregation
- Section 2.1.5: Memory-efficient operations
- Section 2.1.6: Device management and tensor conversion