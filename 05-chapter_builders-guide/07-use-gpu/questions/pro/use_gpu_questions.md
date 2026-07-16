# GPU Usage Chapter - Deep Learning Course Questions

> **COMPILATION FILE — NOT A STANDALONE EXAM ITEM.**
> This document collects all 11 GPU-usage questions (Questions 1–11) in one place for authoring and review purposes. It is not intended to be assigned directly to students. Individual questions live in their own files (`use_gpu_question_01.md` … `use_gpu_question_11.md`) and should be used for exam delivery.

## Question Distribution
- **Foundational (Easy)**: 3 questions
- **Application (Medium)**: 5 questions  
- **Synthesis/Analysis (Hard)**: 2 questions
- **Coding Exercise**: 1 question

---

## FOUNDATIONAL QUESTIONS (Easy)

### Question 1: CPU vs GPU Architecture
**Question Type:** Multiple Choice  
**Difficulty Level:** Easy  
**Learning Objective:** Understand the fundamental architectural differences between CPU and GPU for deep learning computations  
**Estimated Time:** 3 minutes  

**Question Text:**
Which of the following best explains why GPUs are generally preferred over CPUs for training deep neural networks?

**Answer Options:**
A) GPUs have higher clock speeds than CPUs
B) GPUs have more cores optimized for parallel processing of simple operations
C) GPUs consume less power than CPUs
D) GPUs have larger cache memory than CPUs

**Correct Answer:** B

**Detailed Explanation:**
GPUs are preferred for deep learning because they contain thousands of smaller, simpler cores designed for parallel processing, whereas CPUs have fewer but more complex cores optimized for sequential processing. Deep learning operations like matrix multiplications can be parallelized effectively across GPU cores. While CPUs typically have higher clock speeds and larger caches per core, these advantages don't compensate for the massive parallelization benefits of GPU architecture in deep learning workloads.

**Related Concepts:** Parallel computing, SIMD operations, matrix operations, computational efficiency

---

### Question 2: Basic Tensor Device Allocation
**Question Type:** Multiple Choice  
**Difficulty Level:** Easy  
**Learning Objective:** Understand basic concepts of tensor device allocation in PyTorch  
**Estimated Time:** 4 minutes  

**Question Text:**
In PyTorch, what happens when you create a tensor without specifying a device?

**Answer Options:**
A) The tensor is automatically allocated to the GPU if available
B) The tensor is allocated to CPU memory by default
C) PyTorch raises an error requiring explicit device specification
D) The tensor is allocated to the device with the most available memory

**Correct Answer:** B

**Detailed Explanation:**
By default, PyTorch tensors are created on the CPU unless explicitly specified otherwise. This is a design choice for predictability and compatibility, as not all systems have GPUs available. To allocate tensors to GPU, you must explicitly specify the device using methods like `.to('cuda')`, `.cuda()`, or by creating tensors directly on the device using `torch.tensor(data, device='cuda')`. This default behavior ensures that PyTorch code runs on any system, with GPU usage being an explicit optimization choice.

**Related Concepts:** Tensor creation, device specification, CPU/GPU memory spaces, PyTorch defaults

---

### Question 3: Memory Management Basics
**Question Type:** Multiple Choice  
**Difficulty Level:** Easy  
**Learning Objective:** Understand basic GPU memory management concepts  
**Estimated Time:** 3 minutes  

**Question Text:**
What is the primary limitation when working with GPU memory compared to system RAM?

**Answer Options:**
A) GPU memory is slower than system RAM
B) GPU memory capacity is typically much smaller than system RAM
C) GPU memory cannot store floating-point numbers
D) GPU memory requires special data structures

**Correct Answer:** B

**Detailed Explanation:**
The primary limitation of GPU memory is its typically smaller capacity compared to system RAM. While modern GPUs may have 8-32GB of memory, system RAM commonly ranges from 16-128GB or more. This limitation means that large datasets, models, or batch sizes may not fit entirely in GPU memory, requiring techniques like gradient accumulation, model parallelism, or data streaming. GPU memory is actually faster than system RAM for GPU computations, but the capacity constraint is the main practical limitation developers face.

**Related Concepts:** Memory hierarchy, GPU VRAM, batch size limitations, out-of-memory errors

---

## APPLICATION QUESTIONS (Medium)

### Question 4: Tensor Transfer Operations
**Question Type:** Multiple Choice  
**Difficulty Level:** Medium  
**Learning Objective:** Analyze the implications and best practices for transferring tensors between devices  
**Estimated Time:** 5 minutes  

**Question Text:**
Consider the following PyTorch code snippet:
```python
# Assume model is on GPU
x = torch.randn(1000, 1000)  # CPU tensor
y = model(x)
```

What is the most likely outcome and the recommended solution?

**Answer Options:**
A) The code works fine; PyTorch automatically handles device transfer
B) RuntimeError occurs; move x to GPU before passing to model: `x = x.cuda()`
C) The model automatically moves to CPU to process x
D) The operation succeeds but runs very slowly due to repeated transfers

**Correct Answer:** B

**Detailed Explanation:**
This code will raise a RuntimeError because PyTorch requires tensors and model parameters to be on the same device for operations. When the model is on GPU but the input tensor `x` is on CPU, PyTorch cannot perform the forward pass. The recommended solution is to move the input tensor to the same device as the model: `x = x.cuda()` or `x = x.to(device)`. PyTorch does not automatically handle device transfers for performance and memory management reasons - such transfers are expensive operations that should be explicit and controlled by the developer.

**Related Concepts:** Device consistency, tensor-model co-location, explicit transfers, error handling

---

### Question 5: Neural Network GPU Deployment
**Question Type:** Short Answer  
**Difficulty Level:** Medium  
**Learning Objective:** Understand the process and considerations for deploying neural networks on GPU  
**Estimated Time:** 6 minutes  

**Question Text:**
Explain the three essential steps required to properly deploy a pre-trained neural network model for GPU inference, and identify one potential pitfall to avoid during this process.

**Correct Answer:**
The three essential steps are:
1. **Move model to GPU**: Use `model.to('cuda')` or `model.cuda()` to transfer all model parameters and buffers to GPU memory
2. **Set evaluation mode**: Use `model.eval()` to disable dropout, batch normalization updates, and other training-specific behaviors
3. **Transfer input data**: Ensure all input tensors are moved to the same GPU device using `input.to('cuda')`

**Potential pitfall**: Forgetting to move input data to GPU while the model is on GPU, which causes a device mismatch error, or leaving the model in training mode during inference, which can lead to incorrect predictions due to active dropout and batch normalization updates.

**Detailed Explanation:**
Proper GPU deployment requires careful attention to device consistency and model state. The model must be explicitly moved to GPU as PyTorch doesn't automatically handle this. Setting evaluation mode is crucial because many layers behave differently during training vs. inference. Input tensors must be on the same device as the model. A common pitfall is assuming automatic device handling or forgetting about model mode, leading to runtime errors or incorrect results.

**Related Concepts:** Model deployment, inference optimization, device management, training vs evaluation modes

---

### Question 6: Co-location Requirements
**Question Type:** Multiple Choice  
**Difficulty Level:** Medium  
**Learning Objective:** Understand and apply co-location requirements for GPU operations  
**Estimated Time:** 5 minutes  

**Question Text:**
You have a model with some layers on GPU:0 and others on GPU:1. What is the most efficient approach for handling intermediate tensor transfers during forward pass?

**Answer Options:**
A) Keep all intermediate tensors on CPU and transfer only when needed
B) Use `.to(device)` calls for each intermediate tensor as it's passed between layers
C) Implement pipeline parallelism with asynchronous transfers and overlapped computation
D) Move the entire model to a single GPU to avoid transfers

**Correct Answer:** C

**Detailed Explanation:**
Pipeline parallelism with asynchronous transfers and overlapped computation is the most efficient approach for multi-GPU models. This technique allows computation on one GPU to proceed while data transfers occur in parallel, hiding transfer latency. Options A and B would create significant overhead due to frequent synchronous transfers. Option D isn't always feasible due to memory constraints or model size. Modern deep learning frameworks support asynchronous operations that can overlap computation and communication, making pipeline parallelism the optimal solution for models that must span multiple devices.

**Related Concepts:** Pipeline parallelism, asynchronous operations, multi-GPU optimization, latency hiding

---

### Question 7: Memory Optimization Strategies
**Question Type:** Multiple Choice  
**Difficulty Level:** Medium  
**Learning Objective:** Evaluate different strategies for optimizing GPU memory usage  
**Estimated Time:** 6 minutes  

**Question Text:**
Your training process is running out of GPU memory. Rank the following optimization strategies from most to least effective in terms of memory savings (assume all are applicable):

1. Gradient accumulation
2. Mixed precision training (FP16)
3. Gradient checkpointing
4. Reducing batch size

**Answer Options:**
A) 4, 2, 3, 1
B) 3, 2, 1, 4
C) 2, 4, 3, 1
D) 1, 3, 2, 4

**Correct Answer:** B

**Detailed Explanation:**
The ranking from most to least memory savings is: **Gradient checkpointing (3)** can reduce memory by 50-80% by trading computation for memory, recomputing activations during backward pass. **Mixed precision (2)** typically saves 40-50% memory by using 16-bit instead of 32-bit precision. **Gradient accumulation (1)** saves moderate memory by simulating larger batches without storing all activations simultaneously. **Reducing batch size (4)** is linear but may hurt convergence and is often the least preferred option. Gradient checkpointing offers the highest memory savings but increases computational overhead, while mixed precision provides significant savings with minimal performance impact.

**Related Concepts:** Memory optimization, gradient checkpointing, mixed precision, activation memory, trade-offs

---

### Question 8: Performance Bottleneck Identification
**Question Type:** Short Answer  
**Difficulty Level:** Medium  
**Learning Objective:** Identify and analyze common performance bottlenecks in GPU deep learning workflows  
**Estimated Time:** 7 minutes  

**Question Text:**
A data scientist reports that their GPU utilization is only 30% during training, despite having a large model and sufficient GPU memory. List three potential causes for this low utilization and suggest one diagnostic method for identifying the actual bottleneck.

**Correct Answer:**
**Three potential causes:**
1. **Data loading bottleneck**: CPU preprocessing or I/O operations are slower than GPU computation, causing the GPU to wait for data
2. **CPU-GPU transfer overhead**: Excessive or inefficient data transfers between CPU and GPU memory
3. **Small batch sizes**: Insufficient parallelism to fully utilize GPU cores

**Diagnostic method**: Use profiling tools like PyTorch Profiler, nvidia-smi, or nvprof to monitor GPU utilization, memory bandwidth, data loading times, and kernel execution. This will reveal whether the bottleneck is in data loading, memory transfers, or computation.

**Detailed Explanation:**
Low GPU utilization typically indicates that the GPU is waiting for something else in the pipeline. Data loading is the most common bottleneck, especially with complex preprocessing. Transfer overhead occurs when data movement between devices is inefficient. Small batch sizes fail to utilize GPU's parallel processing capabilities. Profiling tools provide detailed insights into where time is spent, enabling targeted optimization.

**Related Concepts:** Performance profiling, data pipeline optimization, GPU utilization, bottleneck analysis

---

## SYNTHESIS/ANALYSIS QUESTIONS (Hard)

### Question 9: Advanced Memory Management Analysis
**Question Type:** Essay/Analysis  
**Difficulty Level:** Hard  
**Learning Objective:** Synthesize knowledge of memory management to solve complex optimization scenarios  
**Estimated Time:** 12 minutes  

**Question Text:**
You're training a transformer model with 1B parameters on a GPU with 16GB memory. The model weights require 4GB, but you're getting out-of-memory errors with a batch size of 8. Analyze this scenario and propose a comprehensive solution that considers: (1) memory allocation breakdown, (2) specific optimization techniques, and (3) trade-offs of your approach.

**Correct Answer:**
**Memory allocation breakdown:**
- Model weights: 4GB (given)
- Gradients: 4GB (same size as weights)
- Optimizer states (Adam): 8GB (2x weights for momentum and variance)
- Activations: Variable, likely 2-4GB with batch size 8
- Total: ~18-20GB, exceeding 16GB capacity

**Optimization techniques:**
1. **Gradient checkpointing**: Reduce activation memory by 60-80%, trading computation for memory
2. **Mixed precision (FP16)**: Halve memory for weights, gradients, and activations
3. **Gradient accumulation**: Use batch size 2 with 4 accumulation steps to simulate batch size 8
4. **Optimizer state sharding**: Use optimizers like Adafactor that require less memory than Adam

**Trade-offs:**
- Gradient checkpointing increases training time by ~20-30%
- Mixed precision may affect numerical stability (requires loss scaling)
- Gradient accumulation maintains effective batch size but increases iteration time
- Alternative optimizers may converge differently than Adam

**Detailed Explanation:**
The primary issue is that total memory requirements exceed available GPU memory. A transformer's memory usage includes not just model weights but also gradients, optimizer states, and activations. The solution requires combining multiple techniques: gradient checkpointing for activation memory, mixed precision for overall reduction, and gradient accumulation to maintain effective batch size while fitting in memory.

**Related Concepts:** Memory profiling, activation memory, optimizer states, numerical precision, memory-computation trade-offs

---

### Question 10: Multi-GPU Strategy Analysis
**Question Type:** Case Study Analysis  
**Difficulty Level:** Hard  
**Learning Objective:** Evaluate and design complex multi-GPU training strategies  
**Estimated Time:** 25 minutes  

**Scope note:** Advanced synthesis question drawing on material beyond a single chapter (distributed systems, interconnect topology, production ML infrastructure). Intended as a bonus or project question rather than a standard timed exam item. Assume NVLink within each server node and 100 Gb/s Ethernet between nodes unless stated otherwise; both pipeline-parallel and tensor-parallel hybrid answers are accepted (see Correct Answer).

**Question Text:**
A research team wants to train a 10B parameter language model using 8 GPUs (each with 24GB memory). The GPUs are connected via NVLink within each server node; nodes communicate over 100 Gb/s Ethernet. They're considering three approaches: (1) Data Parallel with gradient synchronization, (2) Model Parallel splitting layers across GPUs, (3) Hybrid approach combining both. Analyze each approach considering memory efficiency, communication overhead, and implementation complexity. Recommend the optimal strategy and justify your choice.

**Correct Answer:**
**Analysis of approaches:**

**Data Parallel:**
- Memory: Each GPU holds full model (requires ~40GB with optimizer states - won't fit)
- Communication: All-reduce gradients after each backward pass
- Complexity: Simple implementation, built-in PyTorch support
- Verdict: Infeasible due to memory constraints

**Model Parallel:**
- Memory: Distributes model across GPUs (~5GB per GPU), feasible
- Communication: Forward/backward activations between adjacent layers
- Complexity: High implementation complexity, requires careful layer placement
- Issues: Sequential execution limits GPU utilization, load balancing challenges

**Hybrid (Pipeline + Data Parallel):**
- Memory: Pipeline stages (2-4 GPUs) with data parallel replicas
- Communication: Both gradient synchronization and activation passing
- Complexity: Very high, requires sophisticated scheduling
- Benefits: Better GPU utilization through micro-batching

**Recommendation: Hybrid approach (two equally valid variants)**

*Variant A — Pipeline + Data Parallel (e.g., DeepSpeed / FairScale):*
- Use 2 pipeline stages across 4 GPUs each, with data-parallel replicas between the two stage groups, and micro-batching within each pipeline
- Better for bandwidth-limited inter-node setups (PCIe or slower NVLink)

*Variant B — Tensor + Data Parallel (e.g., Megatron-LM):*
- Split attention heads and MLP columns within each node (tensor parallelism), then replicate across nodes with data parallelism
- Better for high-bandwidth NVLink within a node, reduces pipeline-bubble overhead

Both variants enable the 10B model to fit in memory across 8 x 24 GB GPUs and are used in production. A correct answer recommending either variant, with sound justification, should receive full credit.

**Detailed Explanation:**
With 10B parameters, pure data parallel is impossible due to memory constraints (each GPU would need ~40 GB for weights + optimizer states). Naive model parallel enables training but sequential execution limits GPU utilization. The hybrid approach offers the best balance. Pipeline parallelism (Variant A) overlaps computation and communication via micro-batching and suits lower-bandwidth interconnects. Tensor parallelism (Variant B) splits individual weight matrices across GPUs within a node, eliminating pipeline bubbles at the cost of requiring high-bandwidth all-reduce within the node (NVLink). In practice, both strategies are used and the choice depends on interconnect topology; either answer is acceptable here.

**Related Concepts:** Distributed training, pipeline parallelism, gradient synchronization, memory scaling, communication patterns

---

## CODING EXERCISE

### Question 11: Practical GPU Implementation
**Question Type:** Coding Exercise  
**Difficulty Level:** Medium  
**Learning Objective:** Implement proper GPU usage patterns in PyTorch with error handling and optimization  
**Estimated Time:** 20 minutes  

**Question Text:**
Write a PyTorch function `gpu_inference()` that:
1. Takes a model, input tensor, and optional device parameter
2. Handles device placement automatically (CPU fallback if GPU unavailable)
3. Implements proper memory management (clears cache after inference)
4. Returns results on CPU regardless of computation device
5. Includes appropriate error handling

Provide test code demonstrating your function with a simple neural network.

**Correct Answer:**
```python
import torch
import torch.nn as nn

def gpu_inference(model, input_tensor, device=None):
    """
    Perform inference with automatic GPU handling and memory management.
    
    Args:
        model: PyTorch model
        input_tensor: Input tensor
        device: Target device (if None, auto-select)
    
    Returns:
        Output tensor on CPU
    """
    # Determine target device
    if device is None:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    try:
        # Store original devices for cleanup
        original_model_device = next(model.parameters()).device
        original_input_device = input_tensor.device
        
        # Move model and input to target device
        model = model.to(device)
        input_tensor = input_tensor.to(device)
        
        # Set model to evaluation mode
        model.eval()
        
        # Perform inference with no gradient computation
        with torch.no_grad():
            output = model(input_tensor)
        
        # Move output back to CPU
        output = output.cpu()
        
        # Clean up GPU memory if used
        if device == 'cuda':
            torch.cuda.empty_cache()
        
        return output
        
    except RuntimeError as e:
        print(f"GPU inference failed: {e}")
        # Fallback to CPU
        if device == 'cuda':
            print("Falling back to CPU inference")
            return gpu_inference(model, input_tensor, device='cpu')
        else:
            raise e
    
    finally:
        # Restore original device placement (optional)
        try:
            model.to(original_model_device)
        except:
            pass

# Test code
def test_gpu_inference():
    # Create a simple model
    class SimpleNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = nn.Linear(10, 5)
            
        def forward(self, x):
            return self.linear(x)
    
    # Test the function
    model = SimpleNet()
    input_data = torch.randn(3, 10)
    
    # Test with automatic device selection
    result = gpu_inference(model, input_data)
    print(f"Output shape: {result.shape}")
    print(f"Output device: {result.device}")
    
    # Test with explicit GPU (if available)
    if torch.cuda.is_available():
        result_gpu = gpu_inference(model, input_data, device='cuda')
        print(f"GPU result shape: {result_gpu.shape}")
    
    # Test with explicit CPU
    result_cpu = gpu_inference(model, input_data, device='cpu')
    print(f"CPU result shape: {result_cpu.shape}")

if __name__ == "__main__":
    test_gpu_inference()
```

**Detailed Explanation:**
This implementation demonstrates several key GPU usage patterns:
1. **Automatic device selection** with graceful fallback
2. **Proper error handling** with CPU fallback for GPU failures
3. **Memory management** using `torch.cuda.empty_cache()`
4. **Context management** with `torch.no_grad()` for inference
5. **Device consistency** ensuring model and input are co-located
6. **Return standardization** by moving results to CPU

The function handles common edge cases like device unavailability and memory errors, making it robust for production use.

**Related Concepts:** Device management, error handling, memory cleanup, inference optimization, context managers

---

## Summary

This question set covers the complete spectrum of GPU usage in deep learning, from fundamental concepts to advanced optimization strategies. The questions are designed to:

- Build foundational understanding of CPU/GPU differences and basic operations
- Develop practical skills in tensor management and model deployment  
- Challenge students with complex optimization and multi-GPU scenarios
- Provide hands-on coding experience with best practices

Each question includes detailed explanations to reinforce learning and connects to broader concepts in the field. The difficulty progression ensures students develop both theoretical understanding and practical skills essential for effective GPU utilization in deep learning projects.