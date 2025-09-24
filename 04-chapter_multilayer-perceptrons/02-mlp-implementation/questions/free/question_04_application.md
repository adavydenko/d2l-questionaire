# Question 4: Application (Medium)

## Question Type: Scenario-based Problem Solving
## Difficulty Level: Medium
## Learning Objective: Apply knowledge of parameter shapes and memory efficiency
## Estimated Time: 5-7 minutes

## Question:
You are implementing an MLP for a new image classification task with the following specifications:
- Input images: 32×32 RGB images (3 channels)
- Number of classes: 20
- Hidden layer size: 512 units

**Part A:** Calculate the total number of parameters (weights + biases) needed for this MLP.

**Part B:** The chapter mentions that "layer widths are chosen to be divisible by larger powers of 2" for computational efficiency. Explain why this is the case and suggest an alternative hidden layer size that would be more computationally efficient than 512.

## Correct Answer:

### Part A: Parameter Calculation
**Input size:** 32 × 32 × 3 = 3,072 features

**Layer 1 (Input → Hidden):**
- Weight matrix W1: 3,072 × 512 = 1,572,864 parameters
- Bias vector b1: 512 parameters

**Layer 2 (Hidden → Output):**
- Weight matrix W2: 512 × 20 = 10,240 parameters
- Bias vector b2: 20 parameters

**Total parameters:** 1,572,864 + 512 + 10,240 + 20 = **1,583,636 parameters**

### Part B: Computational Efficiency
**Why powers of 2 are efficient:**
1. **Memory alignment:** Modern CPUs and GPUs are optimized for data aligned to powers of 2
2. **Cache efficiency:** Better utilization of CPU/GPU cache lines
3. **Vectorization:** SIMD (Single Instruction, Multiple Data) operations work better with aligned data
4. **Hardware optimization:** GPU warps and memory coalescing work optimally with power-of-2 dimensions

**Alternative hidden layer size:** 
- Current: 512 (already a power of 2, actually efficient)
- If 512 wasn't efficient: **1024** (next power of 2 up) or **256** (power of 2 down)
- Note: 512 = 2^9, so it's already optimally sized

## Extended Analysis:
**Memory considerations:** With ~1.58M parameters using float32 (4 bytes each), the model requires approximately 6.3 MB just for parameters, not including activations and gradients.

## Related Concepts:
- Parameter counting in neural networks
- Memory optimization in deep learning
- Hardware-software co-design
- Computational efficiency

## Reference to Material:
Direct reference to the computational efficiency note in section 5.2.1.1 about choosing layer widths divisible by powers of 2.