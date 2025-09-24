# Question 6: Hidden Layer Calculations

**Question Type:** Fill-in-the-blank  
**Difficulty Level:** Easy  
**Learning Objective:** Test understanding of basic MLP forward pass mathematics

## Question

For a one-hidden-layer MLP with the following notation:
- Input: **X** ∈ ℝⁿˣᵈ (n examples, d features)
- Hidden layer output: **H** ∈ ℝⁿˣʰ (h hidden units)
- Final output: **O** ∈ ℝⁿˣᵍ (q outputs)
- Weights: **W**⁽¹⁾, **W**⁽²⁾ and biases: **b**⁽¹⁾, **b**⁽²⁾

Fill in the mathematical equations for the forward pass:

**H** = σ(______ + ______)

**O** = ______ + ______

Where σ is the activation function.

## Correct Answer

**H** = σ(**X** **W**⁽¹⁾ + **b**⁽¹⁾)

**O** = **H** **W**⁽²⁾ + **b**⁽²⁾

## Explanation

**Forward Pass Mathematics:**

1. **Hidden Layer Computation:**
   - **H** = σ(**X** **W**⁽¹⁾ + **b**⁽¹⁾)
   - **X** **W**⁽¹⁾: Matrix multiplication between input and first layer weights
   - **b**⁽¹⁾: Add bias terms for hidden layer
   - σ(·): Apply activation function element-wise

2. **Output Layer Computation:**
   - **O** = **H** **W**⁽²⁾ + **b**⁽²⁾
   - **H** **W**⁽²⁾: Matrix multiplication between hidden layer output and second layer weights
   - **b**⁽²⁾: Add bias terms for output layer
   - Note: No activation function shown here (depends on the specific task)

**Matrix Dimensions Check:**
- **X** (n×d) × **W**⁽¹⁾ (d×h) = (n×h)
- (n×h) + **b**⁽¹⁾ (1×h) = (n×h) after broadcasting
- **H** (n×h) × **W**⁽²⁾ (h×q) = (n×q)
- (n×q) + **b**⁽²⁾ (1×q) = (n×q) after broadcasting

**Key Points:**
- The activation function σ is applied to the hidden layer but not necessarily to the output
- Bias terms are added after matrix multiplication
- This represents the standard fully-connected (dense) layer computation

## Related Concepts/Topics
- Matrix multiplication
- Forward propagation
- Linear algebra
- Broadcasting
- Activation functions
- Neural network computation

## Estimated Time to Answer
5-6 minutes

## Reference
Section 5.1.1.3, Equation 5.1.3: "𝐇 = σ(𝐗𝐖⁽¹⁾ + 𝐛⁽¹⁾), 𝐎 = 𝐇𝐖⁽²⁾ + 𝐛⁽²⁾"