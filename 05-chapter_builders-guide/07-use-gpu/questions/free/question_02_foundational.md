# Question 2: Foundational (Easy)

## Question Type: True/False
**Difficulty Level:** Easy  
**Learning Objective:** Understand default tensor creation behavior across frameworks

## Question Text:
True or False: By default, tensor *creation* (i.e., where tensor data is stored in memory at the moment you construct a tensor) is on the CPU in PyTorch and MXNet, but JAX and TensorFlow store newly created tensors in GPU memory by default when a GPU is available.

*(Note: This question concerns only where tensor data is initially allocated in memory, not where subsequent operations are dispatched for execution.)*

## Correct Answer:
False

## Detailed Explanation:
The statement is **False**. PyTorch, MXNet, and JAX all default to CPU for tensor creation regardless of whether a GPU is present. TensorFlow 2.x with eager execution can automatically place operations on an available GPU, but tensor creation still defaults to CPU unless an explicit device is specified. No major deep learning framework silently moves tensor storage to the GPU by default, because doing so would make memory management and reproducibility difficult to reason about.

## Estimated Time to Answer: 1-2 minutes

## Related Concepts/Topics:
- Framework differences
- Default device behavior
- Tensor creation
- Device management
