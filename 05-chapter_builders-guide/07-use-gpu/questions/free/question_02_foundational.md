# Question 2: Foundational (Easy)

## Question Type: True/False
**Difficulty Level:** Easy  
**Learning Objective:** Understand default tensor creation behavior across frameworks

## Question Text:
True or False: By default, tensors are created on the CPU in PyTorch and MXNet, but JAX and TensorFlow may default to GPU if available.

## Correct Answer:
True

## Detailed Explanation:
The statement is **True**. According to the material:
- **PyTorch and MXNet**: Tensors are typically created on the CPU by default
- **JAX and TensorFlow**: May default to GPU if available, meaning they can automatically utilize GPU resources for tensor creation when GPUs are present in the system

This difference in default behavior is important to understand when working with different deep learning frameworks, as it affects where computations will occur and may impact performance and memory usage patterns.

## Estimated Time to Answer: 1-2 minutes

## Related Concepts/Topics:
- Framework differences
- Default device behavior
- Tensor creation
- Device management
