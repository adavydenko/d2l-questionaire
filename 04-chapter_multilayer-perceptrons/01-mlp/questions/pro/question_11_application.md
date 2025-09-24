# Question 11: MLP Parameter Calculation

## Question Details
- **Question Number:** 11
- **Question Type:** Problem Solving with Calculations
- **Difficulty Level:** Medium (Application)
- **Learning Objective:** Apply understanding of MLP architecture to calculate network parameters
- **Estimated Time:** 7 minutes

## Question Text
Given an MLP with the following architecture:
- Input layer: 784 features
- Hidden layer 1: 512 neurons (ReLU activation)
- Hidden layer 2: 256 neurons (ReLU activation)
- Output layer: 10 neurons (Softmax activation)

**Calculate:**
1. Total number of weights in the network
2. Total number of biases in the network
3. Total number of trainable parameters
4. If each parameter uses 32-bit (4 bytes) storage, how much memory is needed for the parameters?

## Correct Answer

**1. Total weights:**
- Input to Hidden1: 784 × 512 = 401,408
- Hidden1 to Hidden2: 512 × 256 = 131,072
- Hidden2 to Output: 256 × 10 = 2,560
- **Total weights: 401,408 + 131,072 + 2,560 = 535,040**

**2. Total biases:**
- Hidden1 biases: 512
- Hidden2 biases: 256
- Output biases: 10
- **Total biases: 512 + 256 + 10 = 778**

**3. Total trainable parameters:**
- **Total: 535,040 + 778 = 535,818 parameters**

**4. Memory requirements:**
- **Memory: 535,818 × 4 bytes = 2,143,272 bytes ≈ 2.04 MB**

## Detailed Explanation

**Parameter calculation methodology:**

**Weight matrices:**
For a connection between layer with m neurons to layer with n neurons:
- Weight matrix shape: m × n
- Number of weights: m × n

**Bias vectors:**
Each layer (except input) has one bias per neuron:
- Hidden layer with h neurons: h biases
- Output layer with o neurons: o biases

**Step-by-step calculation:**

**Layer 1 (Input → Hidden1):**
- Matrix shape: [784, 512]
- Weights: 784 × 512 = 401,408
- Biases: 512 (one per hidden neuron)

**Layer 2 (Hidden1 → Hidden2):**
- Matrix shape: [512, 256]
- Weights: 512 × 256 = 131,072
- Biases: 256

**Layer 3 (Hidden2 → Output):**
- Matrix shape: [256, 10]
- Weights: 256 × 10 = 2,560
- Biases: 10

**Memory calculation:**
- 32-bit float = 4 bytes per parameter
- Total memory = parameters × 4 bytes
- 535,818 × 4 = 2,143,272 bytes = 2.04 MB

**General formula:**
For network with layers of sizes [n₀, n₁, n₂, ..., nₗ]:
- Total weights: Σ(nᵢ × nᵢ₊₁) for i = 0 to L-1
- Total biases: Σ(nᵢ) for i = 1 to L
- Total parameters: weights + biases

**Practical implications:**
- **Model size:** 2MB is relatively small by modern standards
- **Training memory:** Actual training requires much more memory for gradients, activations, etc.
- **Parameter dominance:** Most parameters are in early, large layers

## Related Concepts
- Network parameter counting
- Memory requirements
- Model complexity
- Weight matrix dimensions
- Computational efficiency

## References
Section 5.1.1.2 (Incorporating Hidden Layers)