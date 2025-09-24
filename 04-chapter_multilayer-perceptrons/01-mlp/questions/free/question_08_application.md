# Question 8: Debugging Linear Network Problem

**Question Type:** Problem-solving Scenario  
**Difficulty Level:** Medium  
**Learning Objective:** Test ability to identify and solve issues with network design

## Question

A junior data scientist has built a 5-layer neural network for image classification but is getting poor results. Upon investigation, you discover their network architecture is:

```
Input Layer (784 units) 
→ Hidden Layer 1 (256 units)
→ Hidden Layer 2 (128 units) 
→ Hidden Layer 3 (64 units)
→ Hidden Layer 4 (32 units)
→ Output Layer (10 units)
```

However, they forgot to include activation functions between layers.

**Part A:** Explain what problem this creates and why the network performance is poor.

**Part B:** Mathematically demonstrate why this 5-layer network is equivalent to a simpler network.

**Part C:** Propose a solution and explain what activation functions you would add where.

## Expected Answer

**Part A - Problem Identification:**
Without activation functions, each layer performs only an affine transformation (Wx + b). The composition of multiple affine transformations is still an affine transformation, making the entire 5-layer network equivalent to a single linear layer. This severely limits the network's expressive power and ability to learn complex patterns in the data.

**Part B - Mathematical Demonstration:**

Let's denote the transformations:
- Layer 1: **H**₁ = **X****W**₁ + **b**₁
- Layer 2: **H**₂ = **H**₁**W**₂ + **b**₂
- Layer 3: **H**₃ = **H**₂**W**₃ + **b**₃  
- Layer 4: **H**₄ = **H**₃**W**₄ + **b**₄
- Output: **O** = **H**₄**W**₅ + **b**₅

Substituting:
**O** = **X****W**₁**W**₂**W**₃**W**₄**W**₅ + [complex bias term]

This can be simplified to: **O** = **X****W**_equivalent + **b**_equivalent

Where:
- **W**_equivalent = **W**₁**W**₂**W**₃**W**₄**W**₅
- **b**_equivalent = computed from all bias terms

Therefore, the 5-layer network is equivalent to a single linear layer.

**Part C - Solution:**

Add activation functions after each hidden layer:

```
Input Layer (784 units)
→ Hidden Layer 1 (256 units) → ReLU
→ Hidden Layer 2 (128 units) → ReLU
→ Hidden Layer 3 (64 units) → ReLU
→ Hidden Layer 4 (32 units) → ReLU
→ Output Layer (10 units) → Softmax (for classification)
```

**Justification for ReLU:**
- Introduces necessary nonlinearity
- Computationally efficient
- Helps avoid vanishing gradients
- Good empirical performance

**Alternative activation functions:**
- Leaky ReLU (to prevent dead neurons)
- GELU or Swish (potentially better performance)
- Tanh (if zero-centered outputs are desired)

## Related Concepts/Topics
- Function composition
- Affine transformations
- Network expressivity
- Activation function necessity
- Deep learning debugging
- Network architecture design

## Estimated Time to Answer
12-15 minutes

## Reference
Section 5.1.1.3: "An affine function of an affine function is itself an affine function" and equation 5.1.2 showing the mathematical collapse