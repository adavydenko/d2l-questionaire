# Use Gpu - Question 11

**Author:** MiniMax Agent
**Course:** Introduction to Deep Learning
**Level:** 3rd Year Computer Science

---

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